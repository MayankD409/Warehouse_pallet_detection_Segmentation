"""Tests for pallet_inference_node.py, run against stand-in ROS modules (see conftest.py)."""

from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

GROUND_CLASS_ID = 0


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


def segmentation_result(mask, box, class_id=GROUND_CLASS_ID, score=0.9):
    """An ultralytics-style segmentation result holding one mask."""
    boxes = torch.tensor([[*box, score, class_id]], dtype=torch.float32)
    return SimpleNamespace(
        masks=SimpleNamespace(data=torch.from_numpy(mask[None].astype(np.float32))),
        boxes=SimpleNamespace(data=boxes, cls=boxes[:, 5]),
    )


def draw_ground(node, mask):
    """Overlay one ground mask on a black 720x1280 frame, as the node publishes it."""
    frame = np.zeros((720, 1280, 3), np.uint8)
    return node.process_segmentation([segmentation_result(mask, (100, 400, 300, 700))], frame)


# Ground fills rows 400-700 and columns 100-300 of a 720x1280 frame. The model sees the frame at
# half scale with padding above and below it, so in the model's input frame the same region is
# rows 200-350 plus the top padding, columns 50-150.
@pytest.mark.parametrize(
    "model_input_shape, top_padding",
    [
        ((640, 640), 140),  # fixed-size ONNX input: padded to a square
        ((384, 640), 12),  # PyTorch input: padded to a multiple of 32
    ],
)
def test_letterboxed_masks_are_drawn_where_the_object_is(make_node, yolo_calls, model_input_shape, top_padding):
    node = make_node()
    at_image_size = np.zeros((720, 1280), np.float32)
    at_image_size[400:700, 100:300] = 1
    letterboxed = np.zeros(model_input_shape, np.float32)
    letterboxed[200 + top_padding : 350 + top_padding, 50:150] = 1

    expected = draw_ground(node, at_image_size)
    drawn = draw_ground(node, letterboxed)

    tinted = expected[..., 0] > 0  # ground is drawn in blue (BGR); the summary text has no blue
    assert tinted[405:695, 105:295].all()
    assert not tinted[:395].any() and not tinted[706:].any() and not tinted[:, :95].any()
    assert np.array_equal(drawn, expected)
