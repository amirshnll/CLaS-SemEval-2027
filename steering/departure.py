from dataclasses import dataclass
from typing import ClassVar

import torch
from torch import Tensor
from torch.nn.functional import pad


@dataclass(frozen=True)
class Windows:
    prefixes: Tensor
    exits: Tensor
    questions: Tensor
    width: ClassVar[int] = 32
    horizon: ClassVar[int] = 48
    stride: ClassVar[int] = 8

    @classmethod
    def split(cls, tokens: Tensor) -> tuple[Tensor, Tensor]:
        if tokens.ndim != 1 or tokens.dtype != torch.long:
            raise ValueError("Expected one token sequence")
        if len(tokens) < cls.horizon + cls.stride:
            return tokens.new_empty((0, cls.width)), tokens.new_empty(
                (0, cls.horizon)
            )
        stride = cls.stride
        future = tokens[stride:].unfold(0, cls.horizon, stride)
        past = pad(tokens, (cls.width - stride, 0), value=-1).unfold(
            0, cls.width, stride
        )
        return past[: len(future)], future

    def weights(self, size: int) -> Tensor:
        n = len(self.prefixes)
        if (
            not n
            or self.prefixes.shape != (n, self.width)
            or self.prefixes.dtype != torch.long
            or self.exits.shape != (n,)
            or self.questions.shape != (n,)
            or self.questions.dtype != torch.long
            or self.questions.min() < 0
            or self.prefixes.min() < -1
            or self.prefixes.max() >= size
            or not ((self.exits == 0) | (self.exits == 1)).all()
        ):
            raise ValueError("Invalid language observations")
        identifiers, inverse, counts = torch.unique(
            self.questions, return_inverse=True, return_counts=True
        )
        if len(identifiers) < 28 or any(
            len(set(self.questions[self.exits == label].tolist())) < 2
            for label in (0, 1)
        ):
            raise ValueError(
                "Need distinct questions with both language outcomes"
            )
        mass: Tensor = counts[inverse].double().reciprocal()
        return mass


@dataclass(frozen=True)
class ExitModel:
    table: Tensor
    weights: Tensor

    def __post_init__(self) -> None:
        if (
            self.table.ndim != 2
            or self.table.shape[1] != 2
            or not len(self.table)
            or self.weights.shape != (9,)
            or not torch.isfinite(self.weights).all()
            or not torch.isfinite(self.table).all()
            or self.table.abs().max() > 1
        ):
            raise ValueError("Invalid exit model")

    @staticmethod
    def features(table: Tensor, prefixes: Tensor) -> Tensor:
        if (
            prefixes.ndim != 2
            or prefixes.shape[1] < Windows.width
            or prefixes.dtype != torch.long
        ):
            raise ValueError("Expected token histories padded on the left")
        width = Windows.width
        ids = prefixes[:, -width:]
        active = ids.ge(0).unsqueeze(-1)
        signals = table[ids.clamp_min(0)] * active
        signals = torch.cat((signals, signals.abs()), -1)
        return torch.cat(
            [
                signals[:, -n:].sum(1) / active[:, -n:].sum(1).clamp_min(1)
                for n in (Windows.stride, width)
            ],
            1,
        )

    @classmethod
    def fit(cls, table: Tensor, data: Windows) -> "ExitModel":
        mass = data.weights(len(table))
        x = cls.features(table, data.prefixes).double()
        center = (x * mass[:, None]).sum(0) / mass.sum()
        scale = (
            (((x - center).square() * mass[:, None]).sum(0) / mass.sum())
            .sqrt()
            .clamp_min(0.05)
        )
        design = pad((x - center) / scale, (0, 1), value=1.0)
        penalty = torch.eye(9, dtype=design.dtype, device=x.device) * 0.3
        penalty[-1, -1] = 0
        coef = x.new_zeros(9)
        for _ in range(24):
            prob = (design @ coef).sigmoid()
            gradient = (
                design.T @ (mass * (prob - data.exits.double()))
                + penalty @ coef
            )
            curvature = mass * prob * (1 - prob)
            hessian = design.T @ (curvature[:, None] * design) + penalty
            delta = torch.linalg.solve(hessian, gradient)
            coef -= delta
            if delta.abs().max() < 1e-8:
                break
        coefficients = coef[:-1] / scale
        return cls(
            table.float(),
            torch.cat(
                (coefficients, (coef[-1] - center @ coefficients).reshape(1))
            ).float(),
        )

    def risk(self, prefixes: Tensor) -> Tensor:
        x = self.features(self.table, prefixes)
        return (x @ self.weights[:-1] + self.weights[-1]).sigmoid()

    def export(self) -> dict[str, object]:
        ids = self.table.ne(0).any(1).nonzero().flatten()
        return {
            "size": len(self.table),
            "ids": ids.tolist(),
            "values": self.table[ids].tolist(),
            "weights": self.weights.tolist(),
        }

    @classmethod
    def read(
        cls, values: dict[str, object], device: torch.device
    ) -> "ExitModel":
        size = values.get("size")
        if (
            set(values) != {"size", "ids", "values", "weights"}
            or not isinstance(size, int)
            or not 1 <= size <= 1000000
        ):
            raise ValueError("Invalid language vocabulary")
        ids = torch.tensor(values["ids"])
        rows = torch.tensor(values["values"], dtype=torch.float32)
        if (
            ids.ndim != 1
            or not len(ids)
            or ids.dtype != torch.long
            or ids.min() < 0
            or ids.max() >= size
            or not torch.all(ids[1:] > ids[:-1])
            or rows.shape != (len(ids), 2)
        ):
            raise ValueError("Invalid sparse language features")
        table = torch.zeros(size, 2)
        table[ids] = rows
        return cls(
            table.to(device),
            torch.tensor(
                values["weights"], dtype=torch.float32, device=device
            ),
        )
