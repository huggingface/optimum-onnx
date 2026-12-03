# Copyright 2025 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from onnxruntime import SessionOptions
from transformers import OPTConfig, OPTForCausalLM

from optimum.onnxruntime import ORTModelForCausalLM
from optimum.utils import is_transformers_version


@unittest.skipUnless(is_transformers_version(">=", "4.54.0"), "Requires assisted decoding's DynamicCache API")
class ORTAssistedGenerationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        directory = TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        paths = [Path(directory.name) / name for name in ("target", "assistant")]
        cls.torch_models = []
        cls.ort_models = []
        for seed, (layers, path) in enumerate(zip((2, 1), paths), start=1):
            config = OPTConfig(
                vocab_size=32,
                hidden_size=16,
                word_embed_proj_dim=16,
                ffn_dim=32,
                num_hidden_layers=layers,
                num_attention_heads=2,
                max_position_embeddings=64,
                bos_token_id=1,
                pad_token_id=0,
                eos_token_id=None,
                tie_word_embeddings=False,
            )
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seed)
                model = OPTForCausalLM(config).eval()
            model.save_pretrained(path)
            cls.torch_models.append(model)
            options = SessionOptions()
            options.intra_op_num_threads = options.inter_op_num_threads = 1
            cls.ort_models.append(
                ORTModelForCausalLM.from_pretrained(
                    path,
                    export=True,
                    local_files_only=True,
                    provider="CPUExecutionProvider",
                    session_options=options,
                )
            )
        for assistant in (cls.torch_models[1], cls.ort_models[1]):
            assistant.generation_config.num_assistant_tokens = 3
            assistant.generation_config.num_assistant_tokens_schedule = "constant"
            assistant.generation_config.assistant_confidence_threshold = 0.0
        cls.input_ids = torch.tensor([[1, 7, 11, 5]])

    def test_assisted_generation_matches_plain_greedy_output(self):
        kwargs = {
            "input_ids": self.input_ids,
            "attention_mask": torch.ones_like(self.input_ids),
            "max_new_tokens": 8,
            "do_sample": False,
        }
        with torch.inference_mode():
            reference = self.torch_models[0].generate(**kwargs)
            for target, assistant in ((0, 1), (1, 0), (1, 1)):
                with self.subTest(ort_target=bool(target), ort_assistant=bool(assistant)):
                    models = (self.torch_models, self.ort_models)
                    result = models[target][0].generate(**kwargs, assistant_model=models[assistant][1])
                    torch.testing.assert_close(result, reference, rtol=0, atol=0)

    def test_plain_generation_retains_legacy_cache(self):
        with torch.inference_mode():
            result = self.ort_models[0].generate(
                input_ids=self.input_ids,
                attention_mask=torch.ones_like(self.input_ids),
                max_new_tokens=2,
                do_sample=False,
                return_dict_in_generate=True,
            )
        self.assertIsInstance(result.past_key_values, tuple)
