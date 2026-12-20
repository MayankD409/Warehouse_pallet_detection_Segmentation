"""Helpers shared by the ROS 2 node and the test_yolo*.py scripts.

No ROS imports here, so this module can be unit tested without a ROS install.
"""

import os

import cv2
import numpy as np

TRAINED_MODELS_URL = "https://drive.google.com/drive/folders/1Bp9AkuBKCHDWW3z7k4iamuitBH6I3whi?usp=sharing"
DOWNLOAD_HINT = (
    f"Download trained_models/ from {TRAINED_MODELS_URL} and put it in the repository "
    "root (see 'Download the trained models' in the README), or pass --weights."
)


def unletterbox_mask(mask, image_shape):
    """Map a mask from the model's input frame back onto the original image.

    YOLO letterboxes its input: it scales the image to fit 640 px, keeping the aspect
    ratio, then pads the short side (to a multiple of 32 for PyTorch models, to a
    640x640 square for fixed-size ONNX models). Masks can come back in that padded
    frame, e.g. 384x640 or 640x640 for a 720x1280 image. Resizing them straight to the
    image stretches the padding into the picture and shifts every mask, so crop the
    padding off first. The arithmetic matches ultralytics' LetterBox (centred padding).

    Args:
        mask: one (height, width) mask in the model's input frame, or already at image size.
        image_shape: shape of the original image; only (height, width) is used.

    Returns:
        A float32 mask of the image's height and width.
    """
    mask = np.asarray(mask, dtype=np.float32)
    if mask.ndim != 2:
        raise ValueError(f"Expected one mask of shape (height, width), got shape {mask.shape}")

    mask_height, mask_width = mask.shape
    image_height, image_width = image_shape[:2]
    if (mask_height, mask_width) == (image_height, image_width):
        return mask

    gain = min(mask_height / image_height, mask_width / image_width)
    content_height = max(round(image_height * gain), 1)
    content_width = max(round(image_width * gain), 1)
    top = round((mask_height - content_height) / 2 - 0.1)
    left = round((mask_width - content_width) / 2 - 0.1)
    content = mask[top:top + content_height, left:left + content_width]
    return cv2.resize(content, (image_width, image_height), interpolation=cv2.INTER_LINEAR)


def missing_file_message(path, description, hint):
    """Return why `path` cannot be used, or None if it is an existing file."""
    if os.path.isfile(path):
        return None
    return f"{description} not found: {path}\n  {hint}"
