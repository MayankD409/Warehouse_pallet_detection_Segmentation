"""Tests for onnx_transform.py: the export call and the files it writes."""

import importlib
import sys
from pathlib import Path

import pytest


@pytest.fixture
def onnx_transform():
    for dependency in ("ultralytics", "onnx", "onnxsim"):
        pytest.importorskip(dependency)
    return importlib.import_module("onnx_transform")


def run_main(onnx_transform, monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["onnx_transform.py", *map(str, args)])
    onnx_transform.main()


class StrictFakeYOLO:
    """Stands in for ultralytics.YOLO.

    Its export() accepts only the arguments real ultralytics accepts, and writes a stub
    file where ultralytics writes the real one: next to the weights.
    """

    def __init__(self, path, *args, **kwargs):
        self.path = Path(path)

    def export(self, **kwargs):
        from ultralytics.cfg import get_cfg

        get_cfg(overrides=kwargs)  # SyntaxError for any argument ultralytics does not know
        exported = self.path.with_suffix(".onnx")
        exported.write_text(f"exported from {self.path.parent.name}")
        return str(exported)


@pytest.fixture
def optimized_inputs(onnx_transform, monkeypatch):
    """Swap in StrictFakeYOLO, skip the slow optimize step and record what it was given."""
    received = []
    monkeypatch.setattr(onnx_transform, "YOLO", StrictFakeYOLO)
    monkeypatch.setattr(
        onnx_transform,
        "optimize_onnx_model",
        lambda onnx_model_path, output_dir, quantize=True: received.append(Path(onnx_model_path)),
    )
    return received


@pytest.fixture
def stub_weights(tmp_path):
    paths = {}
    for kind in ("detect", "segment"):
        paths[kind] = tmp_path / kind / "best.pt"
        paths[kind].parent.mkdir()
        paths[kind].write_text(kind)
    return paths


def test_each_model_is_exported_to_its_own_file(onnx_transform, optimized_inputs, stub_weights, tmp_path, monkeypatch):
    out = tmp_path / "optimized"
    run_main(
        onnx_transform,
        monkeypatch,
        "--detection_model", stub_weights["detect"],
        "--segmentation_model", stub_weights["segment"],
        "--output_dir", out,
    )

    assert (out / "best_detect.onnx").read_text() == "exported from detect"
    assert (out / "best_segment.onnx").read_text() == "exported from segment"
    assert optimized_inputs == [out / "best_detect.onnx", out / "best_segment.onnx"]


def test_skip_export_reuses_the_files_a_previous_run_wrote(
    onnx_transform, optimized_inputs, stub_weights, tmp_path, monkeypatch
):
    out = tmp_path / "optimized"
    out.mkdir()
    for kind in ("detect", "segment"):
        (out / f"best_{kind}.onnx").write_text(f"earlier {kind} export")

    run_main(
        onnx_transform,
        monkeypatch,
        "--detection_model", stub_weights["detect"],
        "--segmentation_model", stub_weights["segment"],
        "--output_dir", out,
        "--skip_export",
    )

    assert (out / "best_detect.onnx").read_text() == "earlier detect export"
    assert (out / "best_segment.onnx").read_text() == "earlier segment export"
    assert not stub_weights["detect"].with_suffix(".onnx").exists()  # nothing was exported
    assert optimized_inputs == [out / "best_detect.onnx", out / "best_segment.onnx"]


def onnx_task(path):
    """The task ultralytics stored in an exported model's metadata."""
    import onnx

    return {prop.key: prop.value for prop in onnx.load(str(path)).metadata_props}.get("task")


def test_real_export_keeps_detection_and_segmentation_files_apart(onnx_transform, tiny_weights, tmp_path, monkeypatch):
    pytest.importorskip("onnxruntime")
    out = tmp_path / "optimized"

    run_main(
        onnx_transform,
        monkeypatch,
        "--detection_model", tiny_weights["detect"],
        "--segmentation_model", tiny_weights["segment"],
        "--output_dir", out,
        "--quantize",
    )

    assert {path.name: onnx_task(path) for path in out.glob("*.onnx")} == {
        "best_detect.onnx": "detect",
        "best_detect_simplified.onnx": "detect",
        "best_detect_quantized.onnx": "detect",
        "best_segment.onnx": "segment",
        "best_segment_simplified.onnx": "segment",
        "best_segment_quantized.onnx": "segment",
    }
