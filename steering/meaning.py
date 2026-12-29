import re
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass
from typing import ClassVar, cast

import torch
from torch import Tensor
from torch.nn.functional import normalize
from transformers import (
    AutoModel,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)


@dataclass(frozen=True)
class Fidelity:
    similarity: float
    margin: float
    missing_numbers: float
    repetition_rate: float
    empty: bool

    @property
    def value(self) -> float:
        if self.empty:
            return 0.0
        specificity = min(1.0, max(0.0, self.margin / 0.08))
        penalty = 0.25 * self.missing_numbers + self.repetition_rate
        return max(0.0, 0.55 * self.similarity + 0.45 * specificity - penalty)

    @staticmethod
    def numbers(text: str) -> set[str]:
        digits = "".join(
            str(unicodedata.decimal(c)) if c.isdecimal() else c for c in text
        )
        return set(re.findall(r"[0-9]+", digits))

    @classmethod
    def number_loss(cls, original: str, candidate: str) -> float:
        required = cls.numbers(original)
        return len(required - cls.numbers(candidate)) / max(1, len(required))

    @staticmethod
    def repetition(text: str) -> float:
        clean = " ".join(text.casefold().split())
        size = len(clean) - 11
        if size <= 1:
            return 0.0
        windows: set[str] = set()
        for i in range(size):
            stop = i + 12
            windows.add(clean[i:stop])
        return 1.0 - len(windows) / size


@dataclass(frozen=True)
class Anchors:
    answers: list[str]
    vectors: Tensor

    def compare(self, outputs: list[str], vectors: Tensor) -> list[Fidelity]:
        n = len(self.answers)
        if (
            n < 2
            or len(self.vectors) != n
            or not outputs
            or len(outputs) % n
            or len(vectors) != len(outputs)
        ):
            raise ValueError("Expected complete groups of alternative answers")
        owners = torch.arange(n, device=vectors.device).repeat_interleave(
            len(outputs) // n
        )
        scores = vectors @ self.vectors.T
        matched = scores.gather(1, owners[:, None]).squeeze(1)
        scores.scatter_(1, owners[:, None], -torch.inf)
        margins = matched - scores.amax(1)
        return [
            Fidelity(
                sim,
                margin,
                Fidelity.number_loss(self.answers[i], text),
                Fidelity.repetition(text),
                not text.strip() or not self.answers[i].strip(),
            )
            for i, text, sim, margin in zip(
                owners.tolist(),
                outputs,
                matched.tolist(),
                margins.tolist(),
                strict=True,
            )
        ]


@dataclass(frozen=True)
class Encoder:
    model: PreTrainedModel
    tokenizer: PreTrainedTokenizerBase
    device: torch.device
    repository: ClassVar[str] = "intfloat/multilingual-e5-small"
    revision: ClassVar[str] = "614241f622f53c4eeff9890bdc4f31cfecc418b3"

    @classmethod
    def load(cls, device: torch.device) -> "Encoder":
        tokenizer = cast(
            Callable[..., PreTrainedTokenizerBase],
            AutoTokenizer.from_pretrained,
        )
        load = cast(Callable[..., PreTrainedModel], AutoModel.from_pretrained)
        model = load(
            cls.repository, revision=cls.revision, use_safetensors=True
        )
        model.to(device)
        model.train(False)
        return cls(
            model, tokenizer(cls.repository, revision=cls.revision), device
        )

    @staticmethod
    def pool(hidden: Tensor, mask: Tensor) -> Tensor:
        weights = mask.float().unsqueeze(-1)
        return normalize(
            (hidden.float() * weights).sum(1) / weights.sum(1).clamp_min(1),
            dim=1,
        )

    @staticmethod
    def combine(
        parts: Tensor, owners: list[int], lengths: list[int]
    ) -> Tensor:
        target = parts.new_zeros((max(owners) + 1, parts.size(-1)))
        index = torch.tensor(owners, device=parts.device)
        target.index_add_(0, index, parts * parts.new_tensor(lengths)[:, None])
        return normalize(target, dim=1)

    @torch.inference_mode()
    def encode(self, texts: list[str]) -> Tensor:
        if not texts:
            raise ValueError("At least one text required")
        prefix = self.tokenizer.encode("query: ", add_special_tokens=False)
        windows: list[list[int]] = []
        owners: list[int] = []
        lengths: list[int] = []
        for i, ids in enumerate(
            self.tokenizer(texts, add_special_tokens=False, verbose=False)[
                "input_ids"
            ]
        ):
            for start in range(0, max(1, len(ids)), 240):
                stop = start + 240
                piece = ids[start:stop]
                windows.append(
                    self.tokenizer.build_inputs_with_special_tokens(
                        prefix + piece
                    )
                )
                owners.append(i)
                lengths.append(max(1, len(piece)))
        parts: list[Tensor] = []
        for start in range(0, len(windows), 32):
            stop = start + 32
            rows = windows[start:stop]
            width = max(map(len, rows))
            ids_tensor = torch.tensor(
                [
                    row + [self.tokenizer.pad_token_id] * (width - len(row))
                    for row in rows
                ],
                device=self.device,
            )
            mask = ids_tensor.ne(self.tokenizer.pad_token_id)
            output = self.model(
                input_ids=ids_tensor, attention_mask=mask.long()
            )
            parts.append(self.pool(output.last_hidden_state, mask))
        return self.combine(torch.cat(parts), owners, lengths)

    def anchor(self, answers: list[str]) -> Anchors:
        return Anchors(answers, self.encode(answers))
