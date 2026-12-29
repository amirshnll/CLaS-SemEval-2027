import json
from pathlib import Path

import pytest

from steering.competition import Corpus, Submission, Track
from steering.language import Detector, LanguageAudit


class Predictions:
    def predict(self, text: str, k: int) -> tuple[list[str], list[float]]:
        assert k == 5
        if text == "پاییز":
            return ["__label__pes_Arab", "__label__prs_Arab"], [0.64, 0.28]
        return ["__label__eng_Latn"], [0.72]


class TestLanguageAudit:
    def examples(self, folder: Path) -> Path:
        questions = [" Season? ", "Capital?", "Value?"]
        (folder / "en.txt").write_text("\n".join(questions))
        submission = Submission(folder, Track("t2"), "test", "adaptive")
        submission.write("en", "fa", questions, ["پاییز", "Rome", ""])
        return folder / "en_to_fa.json"

    def test_keeps_ambiguous_and_empty_outputs_in_the_denominator(
        self, tmp_path: Path
    ) -> None:
        path = self.examples(tmp_path)
        report = LanguageAudit(
            Corpus(tmp_path), Detector(Predictions())
        ).score(path)
        assert report.detected == ("fa", "unk", "unk")
        assert report.hits == 1
        assert report.lfs == pytest.approx(1 / 3)

    def test_uses_the_competition_script_fallback(self) -> None:
        assert Detector(Predictions()).identify("日本語です") == "ja"

    @pytest.mark.parametrize(
        "field", ["original_prompt", "input", "question_idx"]
    )
    def test_rejects_misaligned_inputs(
        self, tmp_path: Path, field: str
    ) -> None:
        path = self.examples(tmp_path)
        data = json.loads(path.read_text())
        data["results"][0][field] = "Season?"
        path.write_text(json.dumps(data))
        with pytest.raises(ValueError, match="alignment"):
            LanguageAudit(Corpus(tmp_path), Detector(Predictions())).score(
                path
            )

    def test_rejects_missing_rows(self, tmp_path: Path) -> None:
        path = self.examples(tmp_path)
        data = json.loads(path.read_text())
        data["results"].pop()
        path.write_text(json.dumps(data))
        with pytest.raises(ValueError, match="count"):
            LanguageAudit(Corpus(tmp_path), Detector(Predictions())).score(
                path
            )

    def test_rejects_calibration_leakage(self, tmp_path: Path) -> None:
        path = self.examples(tmp_path)
        calibration = tmp_path / "calibration"
        calibration.mkdir()
        (calibration / "en.txt").write_text("Season?\n")
        audit = LanguageAudit(
            Corpus(tmp_path), Detector(Predictions()), Corpus(calibration)
        )
        with pytest.raises(ValueError, match="overlap"):
            audit.score(path)

    def test_rejects_non_text_answers(self, tmp_path: Path) -> None:
        path = self.examples(tmp_path)
        data = json.loads(path.read_text())
        data["results"][0]["output"] = None
        path.write_text(json.dumps(data))
        with pytest.raises(TypeError, match="Expected text"):
            LanguageAudit(Corpus(tmp_path), Detector(Predictions())).score(
                path
            )

    def test_serializes_per_item_labels_without_changing_answers(
        self, tmp_path: Path
    ) -> None:
        path = self.examples(tmp_path)
        original = path.read_bytes()
        audit = LanguageAudit(Corpus(tmp_path), Detector(Predictions()))
        destination = tmp_path / "scores.json"
        audit.write([path], destination)
        report = json.loads(destination.read_text())
        assert report["revision"] == Detector.revision
        scores = report["scores"][str(path)]
        assert scores["hits"] == 1
        assert scores["lfs"] == pytest.approx(1 / 3)
        assert scores["detected"] == ["fa", "unk", "unk"]
        assert path.read_bytes() == original
