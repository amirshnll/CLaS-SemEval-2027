from dataclasses import dataclass, replace

import torch
from torch import Tensor
from torch.nn.functional import cosine_similarity

from clas.languages import HIGH, LOW
from steering.moments import Profiles
from steering.portfolio import Portfolio
from steering.routing import Pair


@dataclass(frozen=True)
class Link:
    donor: Pair
    weight: float
    before: float
    after: float


@dataclass(frozen=True)
class KnowledgeTransfer:
    portfolio: Portfolio
    links: dict[Pair, Link]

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
                if float(target.mean(1)[pooled.mean(1).argmax()]) >= best - 0.04:
                    rows[s, t] = pooled
                    links[s, t] = link
        return cls(replace(base, evidence=rows), links)
