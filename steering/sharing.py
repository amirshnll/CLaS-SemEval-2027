import json
from dataclasses import dataclass, replace
from pathlib import Path
from statistics import mean

import torch
from torch import Tensor
from torch.nn.functional import cosine_similarity

from clas.languages import HIGH, LOW
from steering.meaning import Fidelity
from steering.moments import Profiles
from steering.portfolio import Decision, Portfolio, Prompt
from steering.routing import Pair


@dataclass(frozen=True)
class Link:
    donor: Pair
    weight: float
    before: float
    after: float


@dataclass(frozen=True)
class Confirmation:
    size: int
    hits: int
    fidelity: float
    repetition: float

    def improves(self, base: "Confirmation") -> bool:
        return (
            self.size == base.size
            and self.size >= 2
            and self.hits >= base.hits
            and self.fidelity >= base.fidelity
            and self.repetition <= base.repetition + 0.01
            and (self.hits > base.hits or self.fidelity > base.fidelity + 0.01)
        )


@dataclass(frozen=True)
class VerifiedPortfolio(Portfolio):
    local: Portfolio
    confirmation: dict[Pair, dict[str, Confirmation]]

    def select(self, prompts: list[Prompt], queries: Tensor) -> list[Decision]:
        existing = self.local.select(prompts, queries)
        proposed = super().select(prompts, queries)
        for i, (prompt, current, new) in enumerate(
            zip(prompts, existing, proposed, strict=True)
        ):
            if new.option == current.option:
                continue
            scores = self.confirmation.get(prompt.pair, {})
            previous = scores.get(current.option.name)
            candidate = scores.get(new.option.name)
            if (
                previous is None
                or candidate is None
                or not candidate.improves(previous)
            ):
                proposed[i] = current
        return proposed


@dataclass(frozen=True)
class KnowledgeTransfer:
    portfolio: Portfolio
    links: dict[Pair, Link]

    def confirmed(self, base: Portfolio, path: Path) -> VerifiedPortfolio:
        record = json.loads(path.read_text(encoding="utf-8"))
        if (
            record["model"] != base.model.value
            or record["revision"] != base.model.revision
            or self.portfolio.model != base.model
            or self.portfolio.options != base.options
        ):
            raise ValueError("Mismatched confirmation data")
        evidence: dict[Pair, dict[str, Confirmation]] = {}
        for s, t in self.links:
            scores = {}
            for trial in record["routes"][f"{s}_to_{t}"].get("confirm", []):
                rows = trial["rows"]
                if (
                    not rows
                    or trial["name"] in scores
                    or any(type(r["hit"]) is not bool for r in rows)
                ):
                    raise ValueError("Invalid confirmation trials")
                values = [Fidelity(**r["fidelity"]) for r in rows]
                scores[trial["name"]] = Confirmation(
                    len(rows),
                    sum(r["hit"] for r in rows),
                    mean(f.value for f in values),
                    mean(f.repetition_rate for f in values),
                )
            evidence[s, t] = scores
        return VerifiedPortfolio(
            base.model,
            base.options,
            self.portfolio.evidence,
            base.examples,
            base.excluded,
            base,
            evidence,
        )

    @staticmethod
    def validate(rows: Tensor, donor: Tensor, pair: Pair) -> Link | None:
        if rows.shape != donor.shape or rows.size(1) < 3:
            return None
        held = (rows.sum(1, keepdim=True) - rows) / (rows.size(1) - 1)
        reference = (donor.sum(1, keepdim=True) - donor) / (donor.size(1) - 1)
        before = float((held - rows).square().mean())
        if before < 1e-6:
            return None
        candidates = []
        for weight in (0.1, 0.2, 0.35):
            proposal = torch.lerp(held, reference, weight)
            error = float((proposal - rows).square().mean())
            selected = rows.gather(0, proposal.argmax(0, keepdim=True))
            baseline = rows.gather(0, held.argmax(0, keepdim=True))
            if error < 0.98 * before and selected.mean() >= baseline.mean():
                candidates.append(Link(pair, weight, before, error))
        return min(candidates, key=lambda x: x.after, default=None)

    @classmethod
    @torch.inference_mode()
    def fit(cls, base: Portfolio, profiles: Profiles) -> "KnowledgeTransfer":
        rows = base.evidence.copy()
        links: dict[Pair, Link] = {}
        layers = sorted({o.layer for o in base.options})
        states = profiles.residual[:, layers].flatten(1)
        states = states - states.mean(0)
        for (s, t), target in base.evidence.items():
            if t not in LOW:
                continue
            best = float(target.mean(1).max())
            donors = [
                pair
                for pair, samples in base.evidence.items()
                if pair[0] == s
                and pair[1] in HIGH
                and float(samples.mean(1).max()) > max(0.7, best)
            ]
            if not donors:
                continue
            vectors = states[[profiles.index(pair[1]) for pair in donors]]
            similarity = cosine_similarity(
                vectors, states[profiles.index(t)][None], dim=1
            )
            donor = donors[int(similarity.argmax())]
            source = base.evidence[donor]
            link = cls.validate(target, source, donor)
            if link is not None:
                pooled = torch.lerp(target, source, link.weight)
                if (
                    float(target.mean(1)[pooled.mean(1).argmax()])
                    >= best - 0.04
                ):
                    rows[s, t] = pooled
                    links[s, t] = link
        return cls(replace(base, evidence=rows), links)
