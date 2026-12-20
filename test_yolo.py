"""Run the detection model on one image and save the image with the boxes drawn on.

Usage:
    python3 test_yolo.py path/to/image.png [--weights path/to/best.pt]

The weights default to trained_models/unoptimized/detect/best.pt, where the README
puts the trained models download. The result goes to res_img/detection_<image name>.png.
"""

import argparse
import os
import sys

import cv2
from ultralytics import YOLO

from inference_utils import DOWNLOAD_HINT, missing_file_message

DEFAULT_WEIGHTS = os.path.join("trained_models", "unoptimized", "detect", "best.pt")
OUTPUT_DIR = "res_img"
CONFIDENCE_THRESHOLD = 0.5


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Run the pallet and ground detection model on one image.")
    parser.add_argument("image", help="image to run the model on")
    parser.add_argument(
        "--weights",
        default=DEFAULT_WEIGHTS,
        help=f"detection weights (default: {DEFAULT_WEIGHTS}); "
        "for your own training run, e.g. runs/detect/train/weights/best.pt",
    )
    return parser.parse_args(argv)


def draw_detections(predictions, image):
    """Draw boxes above the confidence threshold onto `image`."""
    for p in predictions:
        for bbox in p.boxes.data.tolist():
            x1, y1, x2, y2, score, class_id = bbox
            x1 = int(x1)
            y1 = int(y1)
            x2 = int(x2)
            y2 = int(y2)
            class_id = int(class_id)

            # Different colors for different classes
            if class_id == 0:  # Ground
                color = (255, 0, 0)  # Blue
            else:  # Pallet
                color = (0, 255, 0)  # Green

            if score < CONFIDENCE_THRESHOLD:
                continue
            cv2.rectangle(image, (x1, y1), (x2, y2), color, 4)
            class_name = "Ground" if class_id == 0 else "Pallet"
            label = f'{class_name}: {score:.2f}'
            cv2.putText(image, label, (x1, y1 - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)


def main(argv=None):
    args = parse_args(argv)
    problems = [
        message
        for message in (
            missing_file_message(args.weights, "Detection weights", DOWNLOAD_HINT),
            missing_file_message(args.image, "Image", "Pass the path of an image to run the model on."),
        )
        if message
    ]
    if problems:
        sys.exit("\n".join(problems))

    print(f"Using test image: {args.image}")
    print(f"Using weight file: {args.weights}")
    image = cv2.imread(args.image)
    if image is None:
        sys.exit(f"Failed to load image: {args.image}")

    model = YOLO(args.weights, task="detect")  # an ONNX file may not record its task
    draw_detections(model(image), image)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    stem = os.path.splitext(os.path.basename(args.image))[0]
    output_path = os.path.join(OUTPUT_DIR, f"detection_{stem}.png")
    cv2.imwrite(output_path, image)
    print(f"Result saved to: {output_path}")
    print("Detection test complete!")


if __name__ == "__main__":
    main()
