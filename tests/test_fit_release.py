from pathlib import Path
from unittest.mock import patch

import pytest

from steering.competition import Corpus
from steering.fit_release import Partitions
from steering.response_effect import Observation
from tests.test_echo_training import corpus, training


def test_translations_share_a_holdout_even_when_reordered(
    tmp_path: Path,
) -> None:
    for code in ("en", "fr"):
        (tmp_path / f"{code}.txt").write_text(
            "".join(f"{code}{i}\n" for i in range(70))
        )
    buckets = Partitions.from_questions(Corpus(tmp_path), ("en", "fr"))
    for i in range(40):
        assert (
            buckets.select(f"  EN{i} ") == buckets.select(f"fr{i}") == i // 10
        )
    assert buckets.select("en40") is None
    assert buckets.select("new question") is None
    assert all(len(b) == 20 for b in buckets.held)
    (tmp_path / "fr.txt").write_text(
        (tmp_path / "fr.txt").read_text().replace("fr12\n", "en0\n")
    )
    with pytest.raises(ValueError):
        Partitions.from_questions(Corpus(tmp_path), ("en", "fr"))


def test_echo_features_leave_out_the_entire_holdout(tmp_path: Path) -> None:
    corpus(tmp_path)
    trainer = training()
    with patch.object(trainer.detector, "identify", return_value="sw"):
        full = trainer.fit(tmp_path, Corpus(tmp_path), ["en"], 2, batch=1)
        subset = trainer.fit(
            tmp_path,
            Corpus(tmp_path),
            ["en"],
            2,
            batch=1,
            held=frozenset({Observation.fingerprint("First")}),
        )
    assert full.answers == 2 and subset.answers == 1
    assert subset.excluded == frozenset({Observation.fingerprint("Second")})
    subset.check(["First"])
