"""Single-device Qwen inference and answer-only LoRA training.

Each load starts from the same base. Public updates are merged before a
fresh private adapter is attached. CPU/FP32 is for small local tests.
"""

import gc
import math
import time
from functools import lru_cache
from pathlib import Path


class Engine:
    def __init__(self, model_id, device="cuda", max_length=2048, max_new_tokens=256,
                 micro=4, batch=16, effective=32):
        import torch
        from transformers import AutoTokenizer

        if min(max_length, max_new_tokens, micro, batch, effective) < 1:
            raise ValueError("All lengths and batch sizes must be positive")
        self.device = torch.device(device)
        self.cuda = self.device.type == "cuda"
        if self.cuda and (not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()):
            raise RuntimeError("CUDA with BF16 support is required for this configuration")
        self.dtype = torch.bfloat16 if self.cuda else torch.float32
        self.model_id = str(model_id)
        self.max_length = max_length
        self.max_new_tokens = max_new_tokens
        self.micro, self.batch, self.effective = micro, batch, effective
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id, padding_side="left")
        if self.tokenizer.eos_token_id is None:
            raise ValueError("Tokenizer requires an EOS token for supervised SQL training")
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        # A small number of evaluation prompts occur in every branch and draw.
        self._format = lru_cache(maxsize=2048)(self._format)
        self.model = None

    def _format(self, prompt):
        # Qwen3 needs a non-thinking assistant prefix. Use this same prefix
        # for training and generation. No gold SQL is passed into the template.
        return self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=True, add_generation_prompt=True, enable_thinking=False,
        )

    def _tokens(self, row):
        answer = self.tokenizer.encode(row["query"], add_special_tokens=False)
        return self._format(row["prompt"]), answer + [self.tokenizer.eos_token_id]

    def lengths(self, row):
        prompt, answer = self._tokens(row)
        return len(prompt), len(answer)

    def _check_length(self, row, count):
        if count > self.max_length:
            raise ValueError(
                f"{row.get('qid', 'example')} needs {count} tokens, limit {self.max_length}. "
                "Increase max_length for all branches. No tokens were truncated."
            )

    def load(self, public=None, private=None):
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM

        self.model = None
        gc.collect()
        if self.cuda:
            torch.cuda.empty_cache()
        base = AutoModelForCausalLM.from_pretrained(
            self.model_id, dtype=self.dtype, device_map={"": str(self.device)},
        )
        for adapter in (public, private):
            if adapter is not None:
                base = PeftModel.from_pretrained(base, str(adapter)).merge_and_unload()
                # PEFT 0.17 leaves metadata on the plain model after removing
                # every LoRA layer. Do not reuse it for the next adapter.
                if "peft_config" in vars(base):
                    del base.peft_config
        self.model = base.eval()
        self.model.config.use_cache = True

    def _training_batch(self, examples):
        """Right pad. Only the SQL continuation and EOS contribute labels."""
        import torch

        width = max(len(p) + len(a) for p, a in examples)
        ids, masks, labels = [], [], []
        for prompt, answer in examples:
            n = len(prompt) + len(answer)
            pad = width - n
            ids.append(prompt + answer + [self.tokenizer.pad_token_id] * pad)
            masks.append([1] * n + [0] * pad)
            labels.append([-100] * len(prompt) + answer + [-100] * pad)
        # Qwen2 and Qwen3 can select positions before applying the large
        # vocabulary head. The logit at t predicts the label at t+1.
        targets = torch.tensor(labels, dtype=torch.long)[:, 1:]
        columns = (targets != -100).any(dim=0).nonzero().flatten()
        return (
            torch.tensor(ids, device=self.device),
            torch.tensor(masks, device=self.device),
            columns.to(self.device),
            targets[:, columns].to(self.device),
        )

    def _loss_sum(self, examples):
        import torch.nn.functional as F

        ids, masks, columns, targets = self._training_batch(examples)
        logits = self.model(
            input_ids=ids, attention_mask=masks, logits_to_keep=columns, use_cache=False,
        ).logits
        return F.cross_entropy(
            logits.float().flatten(0, 1), targets.flatten(), ignore_index=-100, reduction="sum"
        )

    def train(self, rows, out_dir, seed, epochs=1):
        """Use the supplied row order. The caller records and randomizes this order."""
        import torch
        from peft import LoraConfig, PeftModel, get_peft_model

        if self.model is None or isinstance(self.model, PeftModel):
            raise RuntimeError("Call load() before each new training branch")
        if not rows or epochs < 1:
            raise ValueError("Need non-empty training data and at least one epoch")
        examples = [self._tokens(row) for row in rows]
        for row, (p, a) in zip(rows, examples):
            self._check_length(row, len(p) + len(a))
        torch.manual_seed(seed)
        if self.cuda:
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
        started = time.perf_counter()
        config = LoraConfig(
            task_type="CAUSAL_LM", r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        self.model = get_peft_model(self.model, config)
        self.model.config.use_cache = False
        self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.model.train()
        params = [p for p in self.model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(params, lr=1e-4, betas=(0.9, 0.999), weight_decay=0.0)
        total_steps = epochs * math.ceil(len(examples) / self.effective)
        warmup = math.ceil(0.05 * total_steps)
        history = []
        total_nll = 0.0
        for _ in range(epochs):
            for first in range(0, len(examples), self.effective):
                group = examples[first:first + self.effective]
                # Normalize once per optimizer step, including any short last step.
                tokens = sum(len(a) for _, a in group)
                lr = 1e-4 * min(1.0, (len(history) + 1) / warmup)
                optimizer.param_groups[0]["lr"] = lr
                optimizer.zero_grad(set_to_none=True)
                nll = torch.zeros((), device=self.device)
                for offset in range(0, len(group), self.micro):
                    loss = self._loss_sum(group[offset:offset + self.micro])
                    nll += loss.detach()
                    (loss / tokens).backward()
                norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
                optimizer.step()
                total_nll += nll.item()
                history.append({"loss": nll.item() / tokens, "lr": lr,
                                "grad_norm": norm.item(), "answer_tokens": tokens})
        if self.cuda:
            torch.cuda.synchronize(self.device)
        elapsed = time.perf_counter() - started
        peak = torch.cuda.max_memory_allocated(self.device) / 2**20 if self.cuda else None
        self.model.save_pretrained(str(Path(out_dir)), safe_serialization=True,
                                   save_embedding_layers=False)
        answer_tokens = epochs * sum(len(a) for _, a in examples)
        return {
            "seed": seed, "epochs": epochs, "steps": len(history),
            "trainable_parameters": sum(p.numel() for p in params),
            "train_tokens": epochs * sum(len(p) + len(a) for p, a in examples),
            "answer_tokens": answer_tokens, "loss": total_nll / answer_tokens,
            "train_seconds": elapsed, "peak_memory_mib": peak, "history": history,
        }

    def generate(self, rows, seed):
        """One independent draw per row, preserving the input order."""
        import torch

        if self.model is None:
            raise RuntimeError("Call load() before generating")
        self.model.eval()
        torch.manual_seed(seed)
        pad = self.tokenizer.pad_token_id
        eos = self.model.generation_config.eos_token_id
        if eos is None:
            eos = self.tokenizer.eos_token_id
        endings = {eos} if isinstance(eos, int) else set(eos)
        result = []
        with torch.inference_mode():
            for start in range(0, len(rows), self.batch):
                chunk = rows[start:start + self.batch]
                prompts = [self._format(row["prompt"]) for row in chunk]
                for row, prompt in zip(chunk, prompts):
                    self._check_length(row, len(prompt))
                width = max(map(len, prompts))
                ids = [[pad] * (width - len(p)) + p for p in prompts]
                masks = [[0] * (width - len(p)) + [1] * len(p) for p in prompts]
                sequences = self.model.generate(
                    input_ids=torch.tensor(ids, device=self.device),
                    attention_mask=torch.tensor(masks, device=self.device),
                    max_new_tokens=self.max_new_tokens, use_cache=True,
                    pad_token_id=pad, eos_token_id=eos, do_sample=True, temperature=0.7,
                    top_p=0.95, top_k=0, repetition_penalty=1.0, num_beams=1,
                    num_return_sequences=1, return_dict_in_generate=False,
                )
                for prompt, tokens in zip(prompts, sequences[:, width:].tolist()):
                    count = next((i + 1 for i, t in enumerate(tokens) if t in endings), len(tokens))
                    text = self.tokenizer.decode(tokens[:count], skip_special_tokens=True,
                                                 clean_up_tokenization_spaces=False)
                    result.append({"text": text, "prompt_tokens": len(prompt), "output_tokens": count})
        return result
