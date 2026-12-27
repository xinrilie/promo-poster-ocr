from __future__ import annotations

import pytest

from research.layout_ocr import train_yolo


class FakeModel:
    def __init__(self):
        self.train_kwargs = None
        self.export_kwargs = None

    def train(self, **kwargs):
        self.train_kwargs = kwargs
        return "train-result"

    def export(self, **kwargs):
        self.export_kwargs = kwargs
        return "export-result"


def test_train_stage_passes_resolved_data_and_default_run_name(tmp_path):
    data_yaml = tmp_path / "data.yaml"
    data_yaml.write_text("names: {}\n", encoding="utf-8")
    fake = FakeModel()
    seen_weights = []

    def factory(weights):
        seen_weights.append(weights)
        return fake

    result = train_yolo.train_stage(
        "stage1",
        data_yaml,
        base_model="yolo11n.pt",
        epochs=3,
        imgsz=640,
        batch=4,
        project=tmp_path / "runs",
        seed=7,
        workers=0,
        patience=5,
        model_factory=factory,
    )

    assert result == "train-result"
    assert seen_weights == ["yolo11n.pt"]
    assert fake.train_kwargs["data"] == str(data_yaml.resolve())
    assert fake.train_kwargs["epochs"] == 3
    assert fake.train_kwargs["imgsz"] == 640
    assert fake.train_kwargs["batch"] == 4
    assert fake.train_kwargs["name"] == "yolo11n_stage1"
    assert fake.train_kwargs["project"] == str(tmp_path / "runs")
    assert fake.train_kwargs["resume"] is False
    assert fake.train_kwargs["seed"] == 7
    assert fake.train_kwargs["workers"] == 0
    assert fake.train_kwargs["patience"] == 5
    assert "device" not in fake.train_kwargs


def test_train_stage_uses_explicit_name_and_device(tmp_path):
    data_yaml = tmp_path / "data.yaml"
    data_yaml.write_text("names: {}\n", encoding="utf-8")
    fake = FakeModel()
    train_yolo.train_stage(
        "stage2", data_yaml, name="exp_a", device="0", model_factory=lambda weights: fake
    )
    assert fake.train_kwargs["name"] == "exp_a"
    assert fake.train_kwargs["device"] == "0"


def test_train_stage_rejects_unknown_stage_or_missing_data(tmp_path):
    with pytest.raises(ValueError):
        train_yolo.train_stage(
            "stage9", tmp_path / "data.yaml", model_factory=lambda weights: FakeModel()
        )
    data_yaml = tmp_path / "data.yaml"
    data_yaml.write_text("names: {}\n", encoding="utf-8")
    with pytest.raises(FileNotFoundError):
        train_yolo.train_stage(
            "stage1", tmp_path / "missing.yaml", model_factory=lambda weights: FakeModel()
        )


def test_export_onnx_calls_export_with_requested_settings():
    fake = FakeModel()
    result = train_yolo.export_onnx(
        "weights/best.pt", imgsz=640, opset=12, model_factory=lambda weights: fake
    )
    assert result == "export-result"
    assert fake.export_kwargs == {"format": "onnx", "imgsz": 640, "opset": 12}
