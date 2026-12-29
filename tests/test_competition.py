import json
from pathlib import Path

import pytest

from steering.competition import Corpus, Model, Submission, Track


class TestTrack:
    def test_partitions_are_disjoint_and_complete(self) -> None:
        pairs = Track("t2").pairs()
        assert len(pairs) == 100
        assert len(Track("t1").pairs()) == 90
        assert len(Track("t3", "ru").pairs()) == 19
        left = Track("t2").partition(0, 2)
        right = Track("t2").partition(1, 2)
        assert not set(left).intersection(right)
        assert set(pairs) == set(left + right)
        with pytest.raises(ValueError):
            Track("t3", "fa").pairs()
        with pytest.raises(ValueError):
            Track("t2").partition(2, 2)

    def test_model_revisions_are_pinned(self) -> None:
        for model in Model:
            assert len(model.identity("en", "fa", "bf16").revision) == 40


class TestSubmission:
    def test_roundtrip_preserves_every_space_in_input_and_answer(
        self, tmp_path: Path
    ) -> None:
        (tmp_path / "en.txt").write_text("   سؤال?  \nAnother?\n")
        questions = Corpus(tmp_path).lines("en")
        assert questions == ["   سؤال?  ", "Another?"]
        result = Submission(tmp_path, Track("t2"), "model", "method")
        result.write("en", "fa", questions, [" جواب  \n", "answer"])
        data = json.loads((tmp_path / "en_to_fa.json").read_text())
        assert data["results"][0] == {
            "input": "   سؤال?  ",
            "original_prompt": "   سؤال?  ",
            "question_idx": 0,
            "output": " جواب  \n",
        }
        with pytest.raises(ValueError):
            result.write("en", "fa", questions, ["only one"])

    def test_misalignment_is_not_silently_truncated(
        self, tmp_path: Path
    ) -> None:
        (tmp_path / "en.txt").write_text("a\nb")
        (tmp_path / "fa.txt").write_text("c")
        with pytest.raises(ValueError):
            Corpus(tmp_path).parallel("en", "fa", 1)
