from dataclasses import dataclass
from typing import ClassVar

import torch
from torch import Tensor
from transformers import PreTrainedTokenizerBase


@dataclass(frozen=True)
class TokenCues:
    history: Tensor
    source: Tensor
    shared: bool
    kana: Tensor | None = None
    openers: Tensor | None = None

    scripts: ClassVar[dict[str, str]] = {
        "fa": "arabic",
        "ar": "arabic",
        "ja": "cjk",
        "zh": "cjk",
        "de": "latin",
        "sw": "latin",
        "en": "latin",
        "es": "latin",
        "fr": "latin",
        "it": "latin",
    }

    @staticmethod
    def script(letter: str) -> str:
        if "\u0600" <= letter <= "\u06ff":
            return "arabic"
        if "\u3040" <= letter <= "\u30ff" or "\u3400" <= letter <= "\u9fff":
            return "cjk"
        if "A" <= letter <= "\u024f":
            return "latin"
        return "other"

    @classmethod
    def build(
        cls, tokens: list[str], evidence: Tensor, source: str, target: str
    ) -> "TokenCues":
        if evidence.shape != (len(tokens),) or source == target or not tokens:
            raise ValueError("Expected distinct languages and aligned tokens")
        left = cls.scripts.get(source)
        right = cls.scripts.get(target)
        shared = left is None or right is None or left == right
        context = []
        flags = []
        kana = []
        openers = []
        for word, value in zip(tokens, evidence.tolist(), strict=True):
            letters = [c for c in word if c.isalpha()]
            if target == "ja":
                kana.append(
                    any(
                        "ぁ" <= c <= "ゖ" or "ァ" <= c <= "ヺ" for c in letters
                    )
                )
            openers.append(word.rstrip().endswith(("(", "（")))
            if shared:
                context.append(value if letters else 0.0)
                flags.append(
                    value <= -0.75
                    and len(letters) >= 3
                    and word.startswith(" ")
                )
            else:
                kinds = {cls.script(c) for c in letters}
                flags.append(kinds == {left})
                context.append(
                    float(kinds == {right}) - float(kinds == {left})
                )
        return cls(
            evidence.new_tensor(context),
            torch.tensor(flags, device=evidence.device, dtype=torch.bool),
            shared,
            torch.tensor(kana, device=evidence.device, dtype=torch.bool)
            if kana
            else None,
            torch.tensor(openers, device=evidence.device, dtype=torch.bool),
        )

    @staticmethod
    def marked(table: Tensor, ids: Tensor) -> Tensor:
        return (
            table[ids.clamp(0, len(table) - 1)]
            & (ids >= 0)
            & (ids < len(table))
        )

    def prose(self, prefix: Tensor, paths: Tensor, start: Tensor) -> Tensor:
        valid = torch.ones_like(start, dtype=torch.bool)
        if self.kana is not None:
            valid &= self.marked(self.kana, prefix[:, -32:]).any(1)
        if self.openers is not None:
            before = (
                torch.arange(paths.size(1), device=paths.device)
                < start[:, None]
            )
            valid &= ~(self.marked(self.openers, paths) & before).any(1)
        return valid

    @classmethod
    def load(
        cls,
        tokenizer: PreTrainedTokenizerBase,
        evidence: Tensor,
        source: str,
        target: str,
    ) -> "TokenCues":
        tokens = []
        for start in range(0, len(evidence), 8192):
            tokens.extend(
                tokenizer.batch_decode(
                    [
                        [x]
                        for x in range(start, min(start + 8192, len(evidence)))
                    ],
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=False,
                )
            )
        return cls.build(tokens, evidence, source, target)

    def support(self, ids: Tensor, indices: Tensor, scores: Tensor) -> Tensor:
        size = len(self.source)
        likely = self.source[indices.clamp_max(size - 1)] & (indices < size)
        mass = (scores.float().softmax(1) * likely).sum(1)
        if not self.shared:
            return mass
        others = (scores[:, 1:].float().softmax(1) * likely[:, 1:]).sum(1)
        fresh = ~ids.eq(indices[:, :1]).any(1)
        return torch.where(
            likely[:, 0] & fresh, torch.minimum(mass, others), 0.0
        )
