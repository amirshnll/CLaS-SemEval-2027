from collections import defaultdict
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from steering.channels import Atlas, Channel
from steering.decoder import Decoder
from steering.moments import Profiles
from steering.recurrence import Recurrence
from steering.regulation import Regulator


@dataclass(frozen=True)
class GateEdit:
    history: Recurrence
    rows: Tensor
    indices: Tensor
    reference: Tensor
    mix: Tensor
    regulator: Regulator | None
    changes: Tensor | None
    owners: tuple[int, ...]

    def apply(
        self, module: nn.Module, inputs: tuple[Tensor, ...], output: Tensor
    ) -> Tensor:
        if not self.history.step:
            return output
        if self.regulator is not None:
            logs = self.regulator.trials
            if not any(logs[i] and logs[i][-1].after.mix for i in self.owners):
                return output
        if output.ndim != 3 or output.shape[:2] != (len(self.mix), 1):
            raise ValueError("Expected one cached activation per response")
        current = output[self.rows, 0, self.indices]
        fraction = self.mix[self.rows] * self.history.active[self.rows]
        gap = (self.reference - current.float()).clamp_min(0)
        edited = (current.float() + fraction * gap).to(output.dtype)
        if self.changes is not None:
            self.changes.index_add_(0, self.rows, edited.ne(current).long())
        result = output.clone()
        result[self.rows, 0, self.indices] = edited
        return result


class NeuronSteering:
    def __init__(
        self, atlas: Atlas, profiles: Profiles, regulator: Regulator
    ) -> None:
        self.profiles = profiles
        self.regulator = regulator
        self.selected = tuple(
            self.select(
                atlas.channels.get(code, ()),
                max(0, profiles.gates.size(1) - 3),
            )
            for code in regulator.targets
        )
        self.changes = torch.zeros_like(regulator.mix, dtype=torch.long)

    @staticmethod
    def select(
        channels: tuple[Channel, ...], last: int
    ) -> tuple[Channel, ...]:
        groups: dict[int, list[Channel]] = defaultdict(list)
        for cell in sorted(channels, key=lambda x: -x.score):
            if (
                0 <= cell.layer <= last
                and cell.score > 0
                and len(groups[cell.layer]) < 4
            ):
                groups[cell.layer].append(cell)
        if not groups:
            raise ValueError(
                "Missing selective neurons before the forecast boundary"
            )
        return tuple(
            max(groups.values(), key=lambda cells: sum(c.score for c in cells))
        )

    @contextmanager
    def attach(
        self, decoder: Decoder, history: Recurrence, rows: Tensor | None = None
    ) -> Iterator[None]:
        loop = self.regulator
        if decoder.depth != self.profiles.gates.size(1):
            raise ValueError("Incompatible decoder and neuron profiles")
        if rows is None:
            self.changes.zero_()
            owners = list(range(len(self.selected)))
            mix = loop.mix
        else:
            owners = rows.tolist()
            mix = loop.mix.index_select(0, rows)
        if len(owners) != len(history.active):
            raise ValueError("Mismatched neuron steering batch")
        groups: dict[int, list[tuple[int, int, int]]] = defaultdict(list)
        for row, owner in enumerate(owners):
            code = self.profiles.index(loop.targets[owner])
            for cell in self.selected[owner]:
                groups[cell.layer].append((row, code, cell.index))
        with ExitStack() as stack:
            for layer, entries in groups.items():
                positions, codes, ids = torch.tensor(
                    entries, device=mix.device
                ).unbind(1)
                edit = GateEdit(
                    history,
                    positions,
                    ids,
                    self.profiles.gates[codes, layer, ids].float(),
                    mix,
                    loop if rows is None else None,
                    self.changes if rows is None else None,
                    tuple(dict.fromkeys(i for i, _, _ in entries)),
                )
                gate = decoder.layer(layer).block.get_submodule("mlp.act_fn")
                stack.enter_context(gate.register_forward_hook(edit.apply))
            yield
