import tempfile
import unittest
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

from optimum.onnxruntime.base import ORTSessionMixin
from optimum.onnxruntime.configuration import AutoQuantizationConfig, OptimizationConfig, ORTConfig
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


class ORTSessionSaveTest(unittest.TestCase):
    def test_save_session_with_external_constant(self):
        values = np.array([1, 2], dtype=np.float32)
        output = onnx.helper.make_tensor_value_info("output", onnx.TensorProto.FLOAT, [2])
        constant = onnx.helper.make_node("Constant", [], ["output"], value=onnx.numpy_helper.from_array(values))
        model = onnx.helper.make_model(
            onnx.helper.make_graph([constant], "external_constant", [], [output]),
            opset_imports=[onnx.helper.make_opsetid("", 13)],
            ir_version=8,
        )
        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory) / "model.onnx"
            destination = Path(directory) / "saved"
            onnx.save_model(
                model,
                model_path,
                save_as_external_data=True,
                location="constants.data",
                size_threshold=0,
                convert_attribute=True,
            )
            session = ORTSessionMixin()
            session.initialize_ort_attributes(
                ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
            )
            session.save_session(destination)
            saved_session = ort.InferenceSession(
                str(destination / model_path.name), providers=["CPUExecutionProvider"]
            )
            np.testing.assert_array_equal(saved_session.run(None, {})[0], values)
