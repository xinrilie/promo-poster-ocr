from __future__ import annotations

from PIL import Image

from research.layout_ocr import run_pipeline


def _run_with_fakes(monkeypatch, tmp_path, extra_args):
    img_path = tmp_path / "poster.jpg"
    Image.new("RGB", (20, 30), "white").save(img_path)
    out = tmp_path / "out.json"
    calls = []

    class FakeDetector:
        def __init__(self, weights, stage, **kwargs):
            calls.append(("detector", stage, str(weights), kwargs))

        def __call__(self, image):
            return []

    class FakeOcr:
        def __init__(self):
            calls.append(("ocr",))

    def fake_analyze(image, stage1, stage2, ocr, **kwargs):
        calls.append(("analyze", kwargs))
        return {"cards": [], "headers": [], "footers": []}

    monkeypatch.setattr(run_pipeline.pipeline, "UltralyticsDetector", FakeDetector)
    monkeypatch.setattr(run_pipeline.pipeline, "RapidOCRText", FakeOcr)
    monkeypatch.setattr(run_pipeline.pipeline, "analyze_poster", fake_analyze)
    argv = [
        "--image", str(img_path),
        "--stage1-weights", "s1.pt",
        "--stage2-weights", "s2.pt",
        "--out", str(out),
        *extra_args,
    ]
    assert run_pipeline.main(argv) == 0
    return calls, out


def test_run_pipeline_uses_separate_stage_sizes_and_thresholds(monkeypatch, tmp_path):
    calls, out = _run_with_fakes(
        monkeypatch,
        tmp_path,
        ["--min-card-confidence", "0.3", "--min-element-confidence", "0.4"],
    )
    detectors = [call for call in calls if call[0] == "detector"]
    assert [call[1] for call in detectors] == ["stage1", "stage2"]
    assert detectors[0][3]["imgsz"] == 1024
    assert detectors[0][3]["conf"] == 0.3
    assert detectors[1][3]["imgsz"] == 640
    assert detectors[1][3]["conf"] == 0.4
    assert out.exists()


def test_run_pipeline_accepts_explicit_stage_sizes(monkeypatch, tmp_path):
    calls, _ = _run_with_fakes(
        monkeypatch,
        tmp_path,
        ["--stage1-imgsz", "1280", "--stage2-imgsz", "800"],
    )
    detectors = [call for call in calls if call[0] == "detector"]
    assert detectors[0][3]["imgsz"] == 1280
    assert detectors[1][3]["imgsz"] == 800
