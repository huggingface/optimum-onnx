"""Export PaddleOCR-VL-1.5 as two ONNX graphs and check greedy OCR on local images.

Install this checkout with the onnxruntime extra, transformers==4.57.6, einops,
torchvision, sentencepiece and protobuf. Tested with torch 2.8.0 and torchvision 0.23.0.
After reviewing the checkpoint code at REVISION, run:

    python examples/paddleocr_vl.py --trust-remote-code page.png receipt.png

One still image per call, float32 on CPU, no padding or KV cache. The vision
graph runs once per image. The decoder consumes the full prefix at every step.
The check covers up to 16 generated tokens and writes about 3.6 GB of ONNX files.
"""

import argparse
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from huggingface_hub import snapshot_download
from PIL import Image
from torch import nn
from transformers import AutoModelForImageTextToText, AutoProcessor

from optimum.exporters.onnx import OnnxConfig, export
from optimum.utils import NormalizedConfig


MODEL_ID = "PaddlePaddle/PaddleOCR-VL-1.5"
REVISION = "c58f4eb0888f3eef2be7a5e9b093476b27f4af51"


class VisionConfig(OnnxConfig):
    NORMALIZED_CONFIG_CLASS = NormalizedConfig
    DEFAULT_ONNX_OPSET = 18

    @property
    def inputs(self):
        return {"pixel_values": {0: "patches"}, "image_grid_thw": {}}

    @property
    def outputs(self):
        return {"image_features": {0: "image_tokens"}}

    def generate_dummy_inputs(self, framework="pt", **kwargs):
        size = self._config.vision_config.patch_size
        inputs = {"pixel_values": torch.randn(24, 3, size, size), "image_grid_thw": torch.tensor([[1, 4, 6]])}
        return {k: v.numpy() for k, v in inputs.items()} if framework == "np" else inputs


class DecoderConfig(OnnxConfig):
    NORMALIZED_CONFIG_CLASS = NormalizedConfig
    DEFAULT_ONNX_OPSET = 18

    @property
    def inputs(self):
        return {"input_ids": {1: "sequence"}, "image_features": {0: "image_tokens"}, "image_grid_thw": {}}

    @property
    def outputs(self):
        return {"logits": {}}

    def generate_dummy_inputs(self, framework="pt", **kwargs):
        inputs = {
            "input_ids": torch.tensor(
                [[1, self._config.vision_start_token_id, *([self._config.image_token_id] * 6), 2]]
            ),
            "image_features": torch.randn(6, self._config.hidden_size),
            "image_grid_thw": torch.tensor([[1, 4, 6]]),
        }
        return {k: v.numpy() for k, v in inputs.items()} if framework == "np" else inputs


class Vision(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.config = model.config
        self.tower = model.visual.vision_model
        self.projector = model.mlp_AR

    def forward(self, pixel_values, image_grid_thw):
        # Keep grid dimensions in the graph. The checkpoint converts them to Python tuples.
        h, w = image_grid_thw[0, 1], image_grid_thw[0, 2]
        embeddings = self.tower.embeddings
        x = embeddings.patch_embedding(pixel_values).flatten(1).unsqueeze(0)
        x = x + embeddings.interpolate_pos_encoding(x, h, w, is_after_patchify=True)
        indices = torch.arange(x.shape[1], device=x.device)
        positions = torch.stack((indices // w, indices % w), dim=1)
        angles = self.tower.encoder.rotary_pos_emb(torch.maximum(h, w))[positions].flatten(1).repeat(1, 2)
        rope = (angles.cos(), angles.sin())
        boundaries = torch.stack((h.new_zeros(()), h * w))
        for layer in self.tower.encoder.layers:
            x = layer(x, attention_mask=None, cu_seqlens=boundaries, rope_emb=rope)[0]

        # Group 2x2 neighbors before projection. Adjacent rows are w patches apart.
        x = self.projector.pre_norm(self.tower.post_layernorm(x))
        channels = self.config.vision_config.hidden_size
        x = x.reshape(h // 2, 2, w // 2, 2, channels).transpose(1, 2).reshape(-1, 4 * channels)
        return self.projector.linear_2(self.projector.act(self.projector.linear_1(x)))


def image_positions(input_ids, image_token_id, image_grid_thw):
    """Build three-axis rotary positions for one contiguous span of image tokens."""
    height, width = image_grid_thw[0, 1] // 2, image_grid_thw[0, 2] // 2
    image = input_ids[0] == image_token_id
    start = image.long().argmax()
    index = torch.arange(input_ids.shape[1], device=input_ids.device)
    offset = (index - start).clamp_min(0)
    spatial = torch.stack((torch.zeros_like(offset), offset // width, offset % width))
    # Text following the image resumes one past the largest spatial coordinate.
    text = torch.where(index < start, index, index - height * width + torch.maximum(height, width))
    return torch.where(image, spatial + start, text).unsqueeze(1)


class Decoder(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.config = model.config
        self.decoder = model.model
        self.head = model.lm_head

    def forward(self, input_ids, image_features, image_grid_thw):
        image_token_id = self.config.image_token_id
        positions = image_positions(input_ids, image_token_id, image_grid_thw)
        indices = (input_ids[0] == image_token_id).nonzero().flatten()
        embeds = self.decoder.embed_tokens(input_ids).index_copy(1, indices, image_features.unsqueeze(0))
        length = input_ids.shape[1]
        mask = embeds.new_full((length, length), torch.finfo(embeds.dtype).min).triu(1)
        hidden = self.decoder(
            inputs_embeds=embeds, position_ids=positions, attention_mask=mask[None, None], use_cache=False
        )
        return self.head(hidden.last_hidden_state[:, -1])


def export_graphs(model, output):
    export(Vision(model), VisionConfig(model.config), output / "vision.onnx")
    export(Decoder(model), DecoderConfig(model.config, task="text-generation"), output / "decoder.onnx")


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--trust-remote-code", action="store_true", required=True, help="Run the pinned checkpoint code"
    )
    parser.add_argument("--output", type=Path, default=Path("paddleocr-onnx"))
    parser.add_argument("images", type=Path, nargs="+")
    args = parser.parse_args()
    snapshot = snapshot_download(MODEL_ID, revision=REVISION)
    processor = AutoProcessor.from_pretrained(snapshot, trust_remote_code=args.trust_remote_code)
    model = AutoModelForImageTextToText.from_pretrained(
        snapshot, dtype=torch.float32, attn_implementation="eager", trust_remote_code=args.trust_remote_code
    ).eval()
    export_graphs(model, args.output)
    options = ort.SessionOptions()
    options.intra_op_num_threads = torch.get_num_threads()
    vision, decoder = [
        ort.InferenceSession(str(args.output / name), sess_options=options, providers=["CPUExecutionProvider"])
        for name in ("vision.onnx", "decoder.onnx")
    ]
    message = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "OCR:"}]}]
    prompt = processor.apply_chat_template(message, tokenize=False, add_generation_prompt=True)
    for path in args.images:
        with Image.open(path) as image:
            inputs = processor(text=[prompt], images=[image.convert("RGB")], return_tensors="pt")
        grid = inputs.image_grid_thw.numpy()
        features = vision.run(None, {"pixel_values": inputs.pixel_values.numpy(), "image_grid_thw": grid})[0]
        ids = inputs.input_ids.numpy()
        length = ids.shape[1]
        reference = model.generate(
            **inputs,
            max_new_tokens=16,
            do_sample=False,
            use_cache=False,
            return_dict_in_generate=True,
            output_logits=True,
        )
        for expected in reference.logits:
            logits = decoder.run(None, {"input_ids": ids, "image_features": features, "image_grid_thw": grid})[0]
            np.testing.assert_allclose(logits, expected.numpy(), rtol=1e-4, atol=1e-4, equal_nan=False)
            token = logits.argmax(axis=1, keepdims=True)
            ids = np.concatenate((ids, token), axis=1)
            if token.item() == model.generation_config.eos_token_id:
                break
        np.testing.assert_array_equal(ids, reference.sequences.numpy())
        print(path, processor.tokenizer.decode(ids[0, length:], skip_special_tokens=True))


if __name__ == "__main__":
    main()
