"""Run the segmentation model on one image and save the image with the masks drawn on.

Usage:
    python3 test_yolo_seg.py path/to/image.png [--weights ...] [--detect-weights ...]

Where the segmentation model finds no ground, ground boxes from the detection model
are drawn instead (dashed), as the ROS 2 node does. Both sets of weights default to the
trained_models/ layout from the README. The result goes to
seg_save/segmentation_<image name>.png.
"""

import argparse
import os
import sys

import cv2
import numpy as np
from ultralytics import YOLO

from inference_utils import DOWNLOAD_HINT, missing_file_message, unletterbox_mask

DEFAULT_WEIGHTS = os.path.join("trained_models", "unoptimized", "segment", "best.pt")
DEFAULT_DETECT_WEIGHTS = os.path.join("trained_models", "unoptimized", "detect", "best.pt")
OUTPUT_DIR = "seg_save"
# Lower the confidence threshold to catch more ground areas and weak detections
CONFIDENCE_THRESHOLD = 0.35


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Run the pallet and ground segmentation model on one image.")
    parser.add_argument("image", help="image to run the model on")
    parser.add_argument(
        "--weights",
        default=DEFAULT_WEIGHTS,
        help=f"segmentation weights (default: {DEFAULT_WEIGHTS}); "
        "for your own training run, e.g. runs/segment/train/weights/best.pt",
    )
    parser.add_argument(
        "--detect-weights",
        default=DEFAULT_DETECT_WEIGHTS,
        help=f"detection weights used when no ground is segmented (default: {DEFAULT_DETECT_WEIGHTS}); "
        "skipped if the file does not exist",
    )
    return parser.parse_args(argv)


def draw_segments(results, output_image):
    """Overlay masks above the confidence threshold; return how many of each class were drawn."""
    segment_count = {'ground': 0, 'pallet': 0}
    for result in results:
        if hasattr(result, 'masks') and result.masks is not None:
            for i, (mask, box, cls) in enumerate(zip(result.masks.data, result.boxes.data, result.boxes.cls)):
                # Get class and confidence
                class_id = int(cls.item())
                conf = float(box[4].item())

                # Process mask
                if conf >= CONFIDENCE_THRESHOLD:  # Apply confidence threshold
                    # Map the mask from the model's padded input frame onto the image
                    mask_array = unletterbox_mask(mask.cpu().numpy(), output_image.shape)
                    # Convert to binary mask
                    mask_binary = (mask_array > 0.35).astype(np.uint8)  # Lower mask threshold too

                    # Use different colors for different classes
                    if class_id == 0:  # Ground class
                        color = (255, 0, 0)  # Blue for Ground
                        segment_count['ground'] += 1
                    else:  # Pallet class
                        color = (0, 0, 255)  # Red for Pallet
                        segment_count['pallet'] += 1

                    # Create color overlay
                    overlay = output_image.copy()
                    overlay[mask_binary == 1] = color

                    # Blend with original image
                    alpha = 0.4
                    cv2.addWeighted(overlay, alpha, output_image, 1 - alpha, 0, output_image)

                    # Draw contours
                    contours, _ = cv2.findContours(mask_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    cv2.drawContours(output_image, contours, -1, color, 2)

                    # Add label
                    x1, y1 = map(int, box[:2])
                    class_name = "Ground" if class_id == 0 else "Pallet"
                    label = f"{class_name}: {conf:.2f}"
                    cv2.putText(output_image, label, (x1, y1 - 5),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
    return segment_count


def draw_detected_ground(detection_results, output_image):
    """Draw ground boxes from the detection model, dashed; return how many were drawn."""
    ground_count = 0
    for det_result in detection_results:
        for box in det_result.boxes.data:
            class_id = int(box[5].item())
            conf = float(box[4].item())

            if class_id == 0 and conf >= CONFIDENCE_THRESHOLD:  # Ground class from detection
                x1, y1, x2, y2 = map(int, box[:4])

                # Create a rectangular mask for the ground
                ground_mask = np.zeros(output_image.shape[:2], dtype=np.uint8)
                cv2.rectangle(ground_mask, (x1, y1), (x2, y2), 1, -1)  # Filled rectangle

                # Apply the mask with a different color to distinguish augmented ground
                color = (200, 100, 0)  # Different blue for augmented ground
                overlay = output_image.copy()
                overlay[ground_mask == 1] = color

                # Blend with lower opacity
                alpha = 0.3
                cv2.addWeighted(overlay, alpha, output_image, 1 - alpha, 0, output_image)

                # Draw dashed border to show it's an approximation
                for i in range(0, x2 - x1, 10):
                    cv2.line(output_image, (x1 + i, y1), (min(x1 + i + 5, x2), y1), color, 2)
                    cv2.line(output_image, (x1 + i, y2), (min(x1 + i + 5, x2), y2), color, 2)
                for i in range(0, y2 - y1, 10):
                    cv2.line(output_image, (x1, y1 + i), (x1, min(y1 + i + 5, y2)), color, 2)
                    cv2.line(output_image, (x2, y1 + i), (x2, min(y1 + i + 5, y2)), color, 2)

                # Add label
                label = f"Ground (det): {conf:.2f}"
                cv2.putText(output_image, label, (x1, y1 - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

                ground_count += 1
    return ground_count


def main(argv=None):
    args = parse_args(argv)
    problems = [
        message
        for message in (
            missing_file_message(args.weights, "Segmentation weights", DOWNLOAD_HINT),
            missing_file_message(args.image, "Image", "Pass the path of an image to run the model on."),
        )
        if message
    ]
    if problems:
        sys.exit("\n".join(problems))

    print(f"Using test image: {args.image}")
    image = cv2.imread(args.image)
    if image is None:
        sys.exit(f"Failed to load image: {args.image}")

    print(f"Loading model from: {args.weights}")
    model = YOLO(args.weights, task="segment")  # an ONNX file may not record its task
    print(f"Using lower confidence threshold: {CONFIDENCE_THRESHOLD}")

    # Run detection model first to get ground regions
    if os.path.isfile(args.detect_weights):
        print(f"Using detection model to assist segmentation: {args.detect_weights}")
        detection_results = YOLO(args.detect_weights, task="detect")(image)
    else:
        print(f"Detection model not found at {args.detect_weights}. Proceeding with only segmentation model.")
        detection_results = None

    # Run segmentation model and draw on a copy of the image
    output_image = image.copy()
    segment_count = draw_segments(model(image, conf=CONFIDENCE_THRESHOLD), output_image)

    # If ground segments are missing, use detection results to augment
    if detection_results is not None and segment_count['ground'] == 0:
        print("No ground segments found. Using detection results to augment.")
        segment_count['ground'] += draw_detected_ground(detection_results, output_image)

    # Add a summary text
    summary = f"Segmented: {segment_count['ground']} ground, {segment_count['pallet']} pallets"
    cv2.putText(output_image, summary, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    stem = os.path.splitext(os.path.basename(args.image))[0]
    output_path = os.path.join(OUTPUT_DIR, f"segmentation_{stem}.png")
    cv2.imwrite(output_path, output_image)
    print(f"Custom segmentation result saved to: {output_path}")
    print(f"Segmentation summary: {summary}")
    print("Segmentation test complete!")


if __name__ == "__main__":
    main()
