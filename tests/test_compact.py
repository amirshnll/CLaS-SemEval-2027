from pathlib import Path

import pytest
import torch

from steering.competition import Model, Track
from steering.decoder import Precision, Runtime
from steering.experiment import Experiment, Settings
from steering.prefix import Prefix
from steering.store import PlanStore


def test_compact_prefix_plan_does_not_invent_a_controller(
    tmp_path: Path,
) -> None:
    store = PlanStore(tmp_path)
    key = Model.LLAMA.identity("en", "fa", "fp16")
    prefix = Prefix(12, 4, torch.ones(8), 0.25)
    store.save_prefix(key, prefix)
    saved = store.resolve(key, torch.device("cpu"))
    assert isinstance(saved, Prefix)
    assert (saved.layer, saved.steps, saved.context) == (12, 4, 0.25)
    assert torch.equal(saved.vector, prefix.vector)
    with pytest.raises(TypeError):
        store.load(key, torch.device("cpu"))
    with pytest.raises(ValueError):
        store.resolve(
            Model.LLAMA.identity("en", "fa", "bf16"), torch.device("cpu")
        )
    for bad in (
        Prefix(1, 0, torch.ones(2)),
        Prefix(1, 2, torch.zeros(2), float("nan")),
        Prefix(-1, 4, torch.ones(1)),
    ):
        with pytest.raises(ValueError):
            store.save_prefix(key, bad)


def test_generate_with_a_compact_plan_on_server(tmp_path: Path) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    rt = Runtime.load(
        Model.SMOKE.value,
        Model.SMOKE.revision,
        Precision.FP16,
        torch.device("cuda:0"),
    )
    settings = Settings(Model.SMOKE, Precision.FP16, Track("t2"), 2)
    store = PlanStore(tmp_path / "plans")
    key = Model.SMOKE.identity("en", "fa", "fp16")
    store.save_prefix(
        key,
        Prefix(
            2, 2, torch.ones(rt.decoder.model.config.hidden_size) * 0.01, 0.5
        ),
    )
    (tmp_path / "en.txt").write_text("What is glass?\nWhy does snow melt?\n")
    job = Experiment(rt, settings, store, tmp_path / "reports")
    job.generate(key, tmp_path, tmp_path / "answers", 4)
    assert (tmp_path / "answers" / "en_to_fa.json").exists()
