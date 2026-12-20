#!/usr/bin/env python3
"""Export the trained YOLO models to ONNX, then simplify (and optionally quantize) them.

Writes into --output_dir:
    best_detect.onnx   best_detect_simplified.onnx   best_detect_quantized.onnx (--quantize)
    best_segment.onnx  best_segment_simplified.onnx  best_segment_quantized.onnx (--quantize)
"""
from ultralytics import YOLO
import os
import shutil
import onnx
import onnxsim
import argparse
import numpy as np
from pathlib import Path

def optimize_onnx_model(onnx_model_path, output_dir, quantize=True):
    """
    Optimize an ONNX model with simplification and optional quantization.
    
    Args:
        onnx_model_path: Path to the ONNX model
        output_dir: Directory to save the optimized model
        quantize: Whether to apply quantization
    
    Returns:
        Path to the optimized model
    """
    print(f"Optimizing ONNX model: {onnx_model_path}")
    
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Load the ONNX model
    model = onnx.load(onnx_model_path)
    
    # Simplify the model
    model_simp, check = onnxsim.simplify(model)
    if not check:
        print("Simplified ONNX model could not be validated")
    else:
        print("Simplified ONNX model validated")
        model = model_simp
    
    # Get the filename without extension
    base_name = Path(onnx_model_path).stem
    
    # Save the simplified model
    optimized_path = os.path.join(output_dir, f"{base_name}_simplified.onnx")
    onnx.save(model, optimized_path)
    print(f"Saved simplified model to {optimized_path}")
    
    # Apply quantization if requested
    if quantize:
        from onnxruntime.quantization import quantize_dynamic, QuantType
        
        quantized_path = os.path.join(output_dir, f"{base_name}_quantized.onnx")
        quantize_dynamic(optimized_path, quantized_path, weight_type=QuantType.QUInt8)
        print(f"Saved quantized model to {quantized_path}")
        return quantized_path
    
    return optimized_path

def onnx_output_path(output_dir, kind):
    """Path of the exported ONNX model for `kind` ('detect' or 'segment').

    Each model needs its own name: optimize_onnx_model names its outputs after this
    file, in the same folder for both models.
    """
    return os.path.join(output_dir, f"best_{kind}.onnx")

def export_to_onnx(model_path, onnx_path):
    """Export YOLO weights to ONNX at `onnx_path`.

    Ultralytics takes no output path: it writes the file next to the weights
    (e.g. detect/best.onnx), so move it to the chosen name afterwards.
    """
    exported_path = YOLO(model_path).export(format="onnx", imgsz=640, opset=12, simplify=True)
    shutil.move(exported_path, onnx_path)  # replaces an earlier export of the same name
    return onnx_path

def main():
    parser = argparse.ArgumentParser(description='ONNX Model Optimization')
    parser.add_argument('--detection_model', type=str, 
                       default=os.path.join("trained_models", "unoptimized", "detect", "best.pt"),
                       help='Path to the detection model')
    parser.add_argument('--segmentation_model', type=str, 
                       default=os.path.join("trained_models", "unoptimized", "segment", "best.pt"),
                       help='Path to the segmentation model')
    parser.add_argument('--output_dir', type=str, 
                       default="trained_models/optimized",
                       help='Directory to save optimized models')
    parser.add_argument('--quantize', action='store_true',
                       help='Apply quantization to the model')
    parser.add_argument('--skip_export', action='store_true',
                       help='Skip PyTorch to ONNX export if ONNX already exists')
    args = parser.parse_args()
    
    # Create output directory if it doesn't exist
    os.makedirs(args.output_dir, exist_ok=True)
    
    models = [
        ("detection", "detect", args.detection_model),
        ("segmentation", "segment", args.segmentation_model),
    ]
    for name, kind, model_path in models:
        if not os.path.exists(model_path):
            print(f"Warning: {name.capitalize()} model not found at {model_path}")
            continue

        # Export to ONNX if needed
        onnx_path = onnx_output_path(args.output_dir, kind)
        if args.skip_export and os.path.exists(onnx_path):
            print(f"Using existing ONNX {name} model: {onnx_path}")
        else:
            print(f"Exporting {name} model from {model_path} to ONNX...")
            export_to_onnx(model_path, onnx_path)

        # Optimize the exported ONNX model
        optimize_onnx_model(onnx_path, args.output_dir, args.quantize)

if __name__ == "__main__":
    main()