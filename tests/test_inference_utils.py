"""Unit tests for inference_utils.py."""

from pathlib import Path

import numpy as np
import pytest

from inference_utils import TRAINED_MODELS_URL, missing_file_message, unletterbox_mask

REPO_ROOT = Path(__file__).resolve().parents[1]


def box_mask(shape, top, bottom, left, right):
    mask = np.zeros(shape, np.float32)
    mask[top:bottom, left:right] = 1
    return mask


@pytest.mark.parametrize(
    "mask_shape, image_shape, letterboxed_box, image_box",
    [
        # 720x1280 frame, fixed 640x640 ONNX input: half scale, 140 rows of padding on top.
        ((640, 640), (720, 1280), (340, 490, 50, 150), (400, 700, 100, 300)),
        # Same frame, PyTorch input padded to a multiple of 32: 384x640, 12 rows on top.
        ((384, 640), (720, 1280), (212, 362, 50, 150), (400, 700, 100, 300)),
        # Portrait 1280x720 frame: the padding is on the left and right instead.
        ((640, 640), (1280, 720), (50, 150, 340, 490), (100, 300, 400, 700)),
    ],
)
def test_unletterbox_mask_puts_the_object_back_where_it_was(mask_shape, image_shape, letterboxed_box, image_box):
    restored = unletterbox_mask(box_mask(mask_shape, *letterboxed_box), image_shape)

    assert restored.shape == image_shape
    assert np.array_equal(restored > 0.5, box_mask(image_shape, *image_box) > 0.5)


def test_unletterbox_mask_accepts_the_shape_of_a_colour_image():
    restored = unletterbox_mask(box_mask((640, 640), 340, 490, 50, 150), (720, 1280, 3))

    assert restored.shape == (720, 1280)


def test_mask_already_at_image_size_is_left_as_it_is():
    mask = box_mask((720, 1280), 400, 700, 100, 300)

    assert np.array_equal(unletterbox_mask(mask, (720, 1280)), mask)


@pytest.mark.parametrize("dtype", [bool, np.uint8, np.float16])  # cv2.resize rejects bool and float16
def test_masks_of_other_dtypes_are_accepted(dtype):
    restored = unletterbox_mask(box_mask((640, 640), 340, 490, 50, 150).astype(dtype), (720, 1280))

    assert np.array_equal(restored > 0.5, box_mask((720, 1280), 400, 700, 100, 300) > 0.5)


def test_a_stack_of_masks_is_rejected():
    with pytest.raises(ValueError, match="one mask"):
        unletterbox_mask(np.zeros((2, 640, 640), np.float32), (720, 1280))


def iou(a, b):
    return np.logical_and(a, b).sum() / np.logical_or(a, b).sum()


@pytest.mark.parametrize("image_shape", [(720, 1280), (702, 1280), (481, 641), (1280, 720), (300, 400)])
@pytest.mark.parametrize("auto", [True, False], ids=["stride-padded", "square"])
def test_unletterbox_mask_inverts_the_ultralytics_letterbox(image_shape, auto):
    """Letterbox an image with ultralytics' own transform, then map it back."""
    augment = pytest.importorskip("ultralytics.data.augment")
    height, width = image_shape
    original = np.zeros((height, width, 3), np.uint8)
    original[height // 4 : height // 2, width // 3 : 2 * width // 3] = 255

    letterboxed = augment.LetterBox((640, 640), auto=auto, stride=32)(image=original)
    letterboxed_mask = (letterboxed[..., 0] > 200).astype(np.float32)  # padding is grey (114)
    restored = unletterbox_mask(letterboxed_mask, image_shape) > 0.5

    # Scaling down and back up softens the edges by about a pixel (IoU >= 0.986 here). A plain
    # resize that keeps the padding scores 0.54-0.75 on square frames and 0.93 on 16:9 ones.
    assert iou(restored, original[..., 0] > 0) > 0.97


def test_missing_file_message_is_none_for_a_file_that_exists(tmp_path):
    weights = tmp_path / "best.pt"
    weights.write_text("weights")

    assert missing_file_message(weights, "Detection weights", "Download them.") is None


def test_missing_file_message_says_what_is_missing_and_what_to_do(tmp_path):
    message = missing_file_message(tmp_path / "best.pt", "Detection weights", "Download them.")

    assert "Detection weights" in message
    assert str(tmp_path / "best.pt") in message
    assert "Download them." in message


def test_a_directory_does_not_count_as_the_file(tmp_path):
    assert missing_file_message(tmp_path, "Input image", "Pass an image.") is not None


def test_the_download_link_is_the_one_in_the_readme():
    assert TRAINED_MODELS_URL in (REPO_ROOT / "README.md").read_text()
