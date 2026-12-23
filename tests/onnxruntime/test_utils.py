import tempfile
import unittest

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch
from datasets import Dataset
from transformers import BertConfig

from optimum.onnxruntime import ORTQuantizer
from optimum.onnxruntime.configuration import (
    AutoCalibrationConfig,
    AutoQuantizationConfig,
    OptimizationConfig,
    ORTConfig,
)
from optimum.onnxruntime.utils import get_device_for_provider, get_provider_for_device


class ProviderAndDeviceGettersTest(unittest.TestCase):
    def test_get_device_for_provider(self):
        self.assertEqual(get_device_for_provider("CPUExecutionProvider", provider_options={}), torch.device("cpu"))
        self.assertEqual(
            get_device_for_provider("CUDAExecutionProvider", provider_options={"device_id": 1}), torch.device("cuda:1")
        )

    def test_get_provider_for_device(self):
        self.assertEqual(get_provider_for_device(torch.device("cpu")), "CPUExecutionProvider")

        if "ROCMExecutionProvider" in ort.get_available_providers():
            self.assertEqual(get_provider_for_device(torch.device("cuda")), "ROCMExecutionProvider")
        else:
            self.assertEqual(get_provider_for_device(torch.device("cuda")), "CUDAExecutionProvider")


class ORTConfigTest(unittest.TestCase):
    def test_save_and_load(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            quantization_config = AutoQuantizationConfig.arm64(is_static=False, per_channel=False)
            optimization_config = OptimizationConfig(optimization_level=2)
            ort_config = ORTConfig(opset=11, quantization=quantization_config, optimization=optimization_config)
            ort_config.save_pretrained(tmp_dir)
            loaded_ort_config = ORTConfig.from_pretrained(tmp_dir)
            self.assertEqual(ort_config.to_dict(), loaded_ort_config.to_dict())


@pytest.fixture
def calibration_model(tmp_path):
    x = onnx.helper.make_tensor_value_info("x", onnx.TensorProto.FLOAT, [None, 1])
    y = onnx.helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT, [None, 1])
    weight = onnx.numpy_helper.from_array(np.array([[2.0]], dtype=np.float32), name="weight")
    graph = onnx.helper.make_graph(
        [onnx.helper.make_node("MatMul", ["x", "weight"], ["y"])],
        "calibration",
        [x],
        [y],
        initializer=[weight],
    )
    model = onnx.helper.make_model(graph, opset_imports=[onnx.helper.make_opsetid("", 17)], ir_version=9)
    onnx.checker.check_model(model)
    model_path = tmp_path / "model.onnx"
    onnx.save(model, model_path)
    BertConfig().save_pretrained(tmp_path)
    return model_path


def test_partial_fit_accumulates_calibration_shards(calibration_model, tmp_path):
    dataset = Dataset.from_dict({"x": [[-10.0], [2.0], [3.0], [4.0]]})
    config = AutoCalibrationConfig.minmax(dataset)
    quantizer = ORTQuantizer.from_pretrained(calibration_model.parent)
    for shard_index in range(2):
        quantizer.partial_fit(
            dataset.shard(2, shard_index),
            config,
            onnx_augmented_model_name=tmp_path / "sharded.onnx",
            operators_to_quantize=["MatMul"],
        )

    ranges = quantizer.compute_ranges()
    np.testing.assert_array_equal(np.asarray(ranges["x"].range_value).reshape(-1), [-10.0, 4.0])
    np.testing.assert_array_equal(np.asarray(ranges["y"].range_value).reshape(-1), [-20.0, 8.0])


def test_fit_starts_a_new_calibration(calibration_model, tmp_path):
    quantizer = ORTQuantizer.from_pretrained(calibration_model.parent)
    previous_dataset = Dataset.from_dict({"x": [[-100.0], [50.0]]})
    new_dataset = Dataset.from_dict({"x": [[-1.0], [2.0]]})
    augmented_model = tmp_path / "augmented.onnx"

    quantizer.fit(previous_dataset, AutoCalibrationConfig.minmax(previous_dataset), augmented_model)
    ranges = quantizer.fit(new_dataset, AutoCalibrationConfig.minmax(new_dataset), augmented_model)

    np.testing.assert_array_equal(np.asarray(ranges["x"].range_value).reshape(-1), [-1.0, 2.0])
    np.testing.assert_array_equal(np.asarray(ranges["y"].range_value).reshape(-1), [-2.0, 4.0])
