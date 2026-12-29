from collections.abc import Iterator
from contextlib import ExitStack, contextmanager

from torch import Tensor, nn

from steering.decoder import Decoder, Tokens


class ResidualPool:
    def __init__(self, mask: Tensor) -> None:
        lengths = mask.sum(-1, keepdim=True)
        if (lengths == 0).any():
            raise ValueError("Empty sentence in language corpus")
        self.weights = (mask.float() / lengths).unsqueeze(1)
        self._rows: Tensor | None = None

    def _pool(
        self, block: nn.Module, inputs: tuple[Tensor, ...], output: Tensor
    ) -> None:
        self._rows = self.weights.bmm(output.float()).squeeze(1)

    @property
    def rows(self) -> Tensor:
        if self._rows is None:
            raise RuntimeError("No residuals captured")
        return self._rows

    @contextmanager
    def capture(self, block: nn.Module) -> Iterator[None]:
        self._rows = None
        with block.register_forward_hook(self._pool):
            yield

    @classmethod
    def last(cls, mask: Tensor) -> "ResidualPool":
        if not mask[:, -1].all():
            raise ValueError("Answer start requires left padding")
        last = mask.clone()
        last[:, :-1] = 0
        return cls(last)

    @classmethod
    def collect(
        cls,
        decoder: Decoder,
        tokens: Tokens,
        layers: list[int],
        last: bool = False,
    ) -> dict[int, Tensor]:
        pools = {
            index: cls.last(tokens.mask) if last else cls(tokens.mask)
            for index in layers
        }
        with ExitStack() as stack:
            for index, pool in pools.items():
                stack.enter_context(pool.capture(decoder.layer(index).block))
            decoder.logits(tokens)
        return {index: pool.rows for index, pool in pools.items()}
