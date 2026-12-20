"""Tests for pallet_inference_node.py, run against stand-in ROS modules (see conftest.py)."""

from types import SimpleNamespace

import pytest


@pytest.fixture
def yolo_calls(node_module, monkeypatch):
    """Replace YOLO in the node with a recorder of the (path, task) each model is loaded with."""
    calls = []

    def fake_yolo(path, task=None):
        calls.append((str(path), task))
        return SimpleNamespace(path=str(path), task=task)

    monkeypatch.setattr(node_module, "YOLO", fake_yolo)
    return calls


def test_onnx_models_are_loaded_with_their_task(make_node, yolo_calls, tmp_path):
    detect = tmp_path / "best_detect_fp16.onnx"
    segment = tmp_path / "best_segment_fp16.onnx"
    detect.touch()
    segment.touch()

    make_node(use_onnx=True, onnx_detection_model_path=str(detect), onnx_segmentation_model_path=str(segment))

    assert yolo_calls == [(str(detect), "detect"), (str(segment), "segment")]


def test_missing_onnx_files_fall_back_to_the_pytorch_weights(make_node, yolo_calls, tmp_path):
    make_node(
        use_onnx=True,
        onnx_detection_model_path=str(tmp_path / "absent_detect.onnx"),
        onnx_segmentation_model_path=str(tmp_path / "absent_segment.onnx"),
        detection_model_path="detect.pt",
        segmentation_model_path="segment.pt",
    )

    assert [path for path, _ in yolo_calls] == ["detect.pt", "segment.pt"]


def test_segmentation_onnx_loads_as_segmentation_whatever_its_name(make_node, tiny_weights, tmp_path):
    """Ultralytics 8.3 guessed an ONNX model's task from its file name, and later versions fall back
    to that guess when the file's metadata has no task. Strip the task, use the node's default file
    name, and check the node still gets a segmentation model."""
    onnx = pytest.importorskip("onnx")
    from ultralytics import YOLO

    exported = onnx.load(YOLO(str(tiny_weights["segment"])).export(format="onnx"))
    kept = [prop for prop in exported.metadata_props if prop.key != "task"]
    del exported.metadata_props[:]
    exported.metadata_props.extend(kept)
    renamed = tmp_path / "optimized" / "best_segment_fp16.onnx"
    renamed.parent.mkdir()
    onnx.save(exported, str(renamed))

    node = make_node(
        use_onnx=True,
        onnx_segmentation_model_path=str(renamed),
        onnx_detection_model_path=str(tmp_path / "absent_detect.onnx"),
        detection_model_path=str(tiny_weights["detect"]),
    )

    assert node.segmentation_model.task == "segment"
