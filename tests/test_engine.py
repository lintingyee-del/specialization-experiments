"""Offline tests using tiny random Qwen checkpoints and a local tokenizer."""

from importlib.util import find_spec
import json
from pathlib import Path
import tempfile
import unittest

from engine import Engine


def make_tiny_model(path, family="qwen2"):
    import torch
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import WhitespaceSplit
    from transformers import (AutoModelForCausalLM, PreTrainedTokenizerFast,
                              Qwen2Config, Qwen3Config)

    words = ["[UNK]", "[EOS]", "[PAD]", "user", "assistant", "think", "find",
             "one", "value", "second", "SELECT", "1", "2", "FROM", "t", "column"]
    tokenizer = Tokenizer(WordLevel(dict(zip(words, range(len(words)))), unk_token="[UNK]"))
    tokenizer.pre_tokenizer = WhitespaceSplit()
    fast = PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="[UNK]",
                                  pad_token="[PAD]", eos_token="[EOS]")
    fast.chat_template = (
        "{% for m in messages %}{{ m['role'] + ' ' + m['content'] + ' ' }}{% endfor %}"
        "{% if add_generation_prompt %}assistant {% if enable_thinking %}think {% endif %}{% endif %}"
    )
    fast.save_pretrained(path)
    cfg = Qwen3Config if family == "qwen3" else Qwen2Config
    config = cfg(
        vocab_size=len(fast), hidden_size=32, intermediate_size=64, num_hidden_layers=1,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=128,
        eos_token_id=fast.eos_token_id, pad_token_id=fast.pad_token_id, bos_token_id=fast.eos_token_id,
    )
    torch.manual_seed(18)
    AutoModelForCausalLM.from_config(config).save_pretrained(path)


@unittest.skipUnless(all(find_spec(p) for p in ("torch", "peft", "transformers", "accelerate")),
                     "install GPU package requirements to run the CPU engine tests")
class EngineTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch

        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.tmp = tempfile.TemporaryDirectory()
        cls.path = Path(cls.tmp.name)
        make_tiny_model(cls.path / "qwen2")
        cls.rows = [
            {"qid": "a", "prompt": "find one", "query": "SELECT 1"},
            {"qid": "b", "prompt": "find second value", "query": "SELECT 2 FROM t"},
        ]

    @classmethod
    def tearDownClass(cls):
        import torch

        torch.set_num_threads(cls.threads)
        cls.tmp.cleanup()

    def engine(self, family="qwen2", **kw):
        return Engine(self.path / family, device="cpu", max_new_tokens=4, **kw)

    def test_target_tokens_and_label_mask(self):
        import torch
        import torch.nn.functional as F

        engine = self.engine()
        engine.load()
        self.assertEqual(engine.lengths(self.rows[0]), (4, 3))
        pairs = [engine._tokens(row) for row in self.rows]
        _, _, _, labels = engine._training_batch(pairs)
        self.assertEqual((labels != -100).sum().item(), 8)
        # Compare the loss on the compact vocabulary projection with a full
        # causal forward pass on each unpadded sequence, including its EOS.
        ref = 0.0
        with torch.no_grad():
            for prefix, answer in pairs:
                logits = engine.model(torch.tensor([prefix + answer])).logits
                ref += F.cross_entropy(logits[0, len(prefix)-1:-1], torch.tensor(answer),
                                       reduction="sum").item()
            self.assertAlmostEqual(engine._loss_sum(pairs).item(), ref, places=4)

    def test_separate_training_stages_and_reloading(self):
        import torch

        engine = self.engine(micro=1, effective=2, batch=2)
        engine.load()
        def weights():
            return engine.model.model.layers[0].self_attn.q_proj.weight.detach().clone()

        initial = weights()
        public, private = self.path / "P", self.path / "S"
        info = engine.train(self.rows, public, seed=17)
        json.dumps(info, allow_nan=False)
        self.assertEqual(info["steps"], 1)
        self.assertEqual(info["answer_tokens"], 8)
        self.assertGreater(info["history"][0]["grad_norm"], 0)
        self.assertTrue((public / "adapter_model.safetensors").exists())
        engine.load(public=public)
        updated = weights()
        self.assertFalse(torch.equal(initial, updated))
        engine.train(self.rows[::-1], private, seed=29)
        engine.load(public=public, private=private)
        self.assertFalse(torch.equal(updated, weights()))
        first = engine.generate(self.rows, 123)
        self.assertEqual([r["prompt_tokens"] for r in first], [4, 5])
        self.assertTrue(all(1 <= r["output_tokens"] <= 4 for r in first))
        engine.load(public=public, private=private)
        self.assertEqual(engine.generate([{"prompt": r["prompt"]} for r in self.rows], 123), first)
        engine.load()
        self.assertTrue(torch.equal(initial, weights()))

    def test_one_step_qwen3_and_no_truncation(self):
        make_tiny_model(self.path / "qwen3", "qwen3")
        engine = self.engine(family="qwen3", effective=1)
        engine.load()
        self.assertEqual(engine.lengths(self.rows[0]), (4, 3))
        info = engine.train(self.rows[:1], self.path / "S3", seed=17)
        self.assertEqual(info["steps"], 1)
        engine.load(private=self.path / "S3")
        self.assertEqual(len(engine.generate(self.rows[:1], seed=45)), 1)
        engine.max_length = 6
        with self.assertRaisesRegex(ValueError, "No tokens were truncated"):
            engine.train(self.rows, self.path / "bad", seed=17)


if __name__ == "__main__":
    unittest.main()
