"""Run test_yolo.py and test_yolo_seg.py as a user would, in a fresh working directory."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
pytest.importorskip("ultralytics")

REPO_ROOT = Path(__file__).resolve().parents[1]
MODELS_LINK = "drive.google.com/drive/folders/1Bp9AkuBKCHDWW3z7k4iamuitBH6I3whi"
SCRIPT_TASKS = {"test_yolo.py": "detect", "test_yolo_seg.py": "segment"}


def run_script(script, *args, cwd):
    return subprocess.run(
        [sys.executable, str(REPO_ROOT / script), *map(str, args)],
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,  # the tests look at the exit code themselves
    )


@pytest.fixture
def frame(tmp_path):
    path = tmp_path / "frame.png"
    cv2.imwrite(str(path), np.full((360, 640, 3), 127, np.uint8))
    return path


@pytest.mark.parametrize("script", SCRIPT_TASKS)
def test_missing_weights_stop_with_the_download_link(script, frame, tmp_path):
    result = run_script(script, frame, cwd=tmp_path)

    assert result.returncode != 0
    assert MODELS_LINK in result.stderr
    assert "Traceback" not in result.stderr


@pytest.mark.parametrize("script", SCRIPT_TASKS)
def test_missing_image_is_reported_by_name(script, tiny_weights, tmp_path):
    result = run_script(script, tmp_path / "no_such_frame.png", "--weights", tiny_weights[SCRIPT_TASKS[script]], cwd=tmp_path)

    assert result.returncode != 0
    assert "no_such_frame.png" in result.stderr
    assert "Traceback" not in result.stderr


def test_weights_are_loaded_with_their_task(frame, tmp_path, monkeypatch):
    """--weights may name an ONNX file, which may not record whether it detects or segments."""
    import test_yolo  # the scripts themselves; their main() guard makes them importable
    import test_yolo_seg

    loaded = []

    def fake_yolo(path, task=None):
        loaded.append((Path(path).name, task))
        return lambda *args, **kwargs: []  # a model that finds nothing

    for script in (test_yolo, test_yolo_seg):
        monkeypatch.setattr(script, "YOLO", fake_yolo)
    for name in ("detect.onnx", "segment.onnx"):
        (tmp_path / name).write_bytes(b"onnx")
    monkeypatch.chdir(tmp_path)

    test_yolo.main([str(frame), "--weights", "detect.onnx"])
    test_yolo_seg.main([str(frame), "--weights", "segment.onnx", "--detect-weights", "detect.onnx"])

    assert loaded == [("detect.onnx", "detect"), ("segment.onnx", "segment"), ("detect.onnx", "detect")]


@pytest.mark.parametrize(
    "script, output",
    [("test_yolo.py", "res_img/detection_frame.png"), ("test_yolo_seg.py", "seg_save/segmentation_frame.png")],
)
def test_weights_in_the_readme_layout_need_no_flags(script, output, tiny_weights, frame, tmp_path):
    # tiny_weights sits in tmp_path/trained_models/unoptimized/, where the README puts the download.
    result = run_script(script, frame, cwd=tmp_path)

    assert result.returncode == 0, result.stderr
    assert cv2.imread(str(tmp_path / output)).shape == (360, 640, 3)
