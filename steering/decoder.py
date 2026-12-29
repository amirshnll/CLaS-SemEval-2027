from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import cast

import torch
from torch import Tensor
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

from steering.hooks import Layer


class Precision(StrEnum):
    FP16 = "fp16"
    BF16 = "bf16"

    def check(self, major: int) -> torch.dtype:
        if self == Precision.BF16 and major < 8:
            raise ValueError(
                "BF16 requires compute capability 8.0 "
                "or newer. Use fp16 only for development."
            )
        return torch.float16 if self == Precision.FP16 else torch.bfloat16


@dataclass(frozen=True)
class Tokens:
    ids: Tensor
    mask: Tensor
    content: Tensor | None = None

    @staticmethod
    def question_mask(
        formatted: list[str], questions: list[str], offsets: Tensor
    ) -> Tensor:
        spans = []
        for prompt, question in zip(formatted, questions, strict=True):
            start = prompt.rfind(question)
            if start < 0:
                question = question.strip()
                start = prompt.rfind(question)
            if start < 0 or not question.strip():
                raise ValueError("Missing question in chat template")
            spans.append((start, start + len(question)))
        bounds = torch.tensor(spans, device=offsets.device)
        left, right = offsets.unbind(-1)
        return (
            (right > left) & (left >= bounds[:, :1]) & (right <= bounds[:, 1:])
        )

    def append(self, extra: Tensor) -> "Tokens":
        return Tokens(
            torch.cat((self.ids, extra), 1),
            torch.cat((self.mask, torch.ones_like(extra)), 1),
        )


class Decoder:
    def __init__(self, model: PreTrainedModel, pad: int) -> None:
        model.train(False)
        self.model = model
        self.pad = pad
        self.depth = int(model.config.num_hidden_layers)

    def layer(self, index: int) -> Layer:
        if not 0 <= index < self.depth:
            raise IndexError(index)
        return Layer(
            self.model.get_submodule(f"model.layers.{index}"),
            int(self.model.config.num_attention_heads),
        )

    @torch.inference_mode()
    def logits(self, batch: Tokens) -> Tensor:
        positions = (batch.mask.cumsum(-1) - 1).clamp_min(0)
        output = self.model(
            input_ids=batch.ids,
            attention_mask=batch.mask,
            position_ids=positions,
            use_cache=False,
            logits_to_keep=1,
        )
        return cast(Tensor, output.logits)[:, -1].float()

    @torch.inference_mode()
    def generate(self, batch: Tokens, limit: int = 1024) -> Tensor:
        generate = cast(Callable[..., Tensor], self.model.generate)
        result = generate(
            input_ids=batch.ids,
            attention_mask=batch.mask,
            do_sample=False,
            num_beams=1,
            max_new_tokens=limit,
            pad_token_id=self.pad,
            repetition_penalty=1.0,
            no_repeat_ngram_size=0,
            return_dict_in_generate=False,
        )
        prompt_length = batch.ids.size(1)
        return result[:, prompt_length:]


@dataclass(frozen=True)
class Runtime:
    decoder: Decoder
    tokenizer: PreTrainedTokenizerBase
    device: torch.device

    @classmethod
    def load(
        cls,
        model_id: str,
        revision: str,
        precision: Precision,
        device: torch.device,
    ) -> "Runtime":
        dtype = precision.check(torch.cuda.get_device_capability(device)[0])
        load_tokenizer = cast(
            Callable[..., PreTrainedTokenizerBase],
            AutoTokenizer.from_pretrained,
        )
        tokenizer = load_tokenizer(
            model_id, revision=revision, padding_side="left"
        )
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            revision=revision,
            dtype=dtype,
            device_map={"": str(device)},
            attn_implementation="sdpa",
        )
        return cls(
            Decoder(model, int(tokenizer.pad_token_id)), tokenizer, device
        )

    def encode(self, texts: list[str], chat: bool = True) -> Tokens:
        questions = texts
        if chat:
            texts = [
                str(
                    self.tokenizer.apply_chat_template(
                        [{"role": "user", "content": q}],
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                )
                for q in texts
            ]
        batch = self.tokenizer(
            texts,
            padding=True,
            return_tensors="pt",
            add_special_tokens=not chat,
            return_offsets_mapping=chat,
        )
        return Tokens(
            batch["input_ids"].to(self.device),
            batch["attention_mask"].to(self.device),
            Tokens.question_mask(texts, questions, batch["offset_mapping"]).to(
                self.device
            )
            if chat
            else None,
        )

    def decode(self, ids: Tensor) -> list[str]:
        return self.tokenizer.batch_decode(
            ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
