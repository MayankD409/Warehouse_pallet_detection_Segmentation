FROM ros:humble-perception

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3-pip \
    python3-dev \
    build-essential \
    git \
    libopencv-dev \
    python3-opencv \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Hold NumPy 1.x for every pip install below: ROS Humble's cv_bridge is built against it.
# Without the constraint a later install pulls NumPy 2 (opencv-python 4.12+ requires it);
# with it, pip picks versions that work with 1.24.3. It is passed to each install with -c
# rather than set in PIP_CONSTRAINT, which would also reach pip's isolated build
# environments and stay set in the running container.
RUN echo 'numpy==1.24.3' > /etc/pip-constraints.txt

# Fix NumPy version to avoid compatibility issues with ROS/CV Bridge
RUN pip3 install --no-cache-dir -c /etc/pip-constraints.txt 'numpy==1.24.3'

# Install PyTorch (CPU version)
RUN pip3 install --no-cache-dir -c /etc/pip-constraints.txt torch==2.0.1+cpu torchvision==0.15.2+cpu --extra-index-url https://download.pytorch.org/whl/cpu

# Install Ultralytics YOLO (8.3.0 is the first release that can load YOLO11 weights).
# Quote every version spec: unquoted, the shell reads ">=" as a redirect and drops the pin.
RUN pip3 install --no-cache-dir -c /etc/pip-constraints.txt 'ultralytics>=8.3.0'

# Install ONNX runtime (CPU version)
RUN pip3 install --no-cache-dir -c /etc/pip-constraints.txt 'onnx>=1.14.0' 'onnxruntime>=1.16.0' 'onnx-simplifier>=0.4.35'

# Install ROS2 Python dependencies
RUN pip3 install --no-cache-dir -c /etc/pip-constraints.txt 'opencv-python>=4.7.0' 'pyyaml>=6.0' 'matplotlib>=3.7.0' 'pillow>=9.4.0' 'tqdm>=4.65.0'

# Fail the build, not the container, if NumPy moved or an import is broken
RUN python3 -c "import cv2, numpy, onnxruntime, ultralytics; assert numpy.__version__ == '1.24.3', numpy.__version__"

# Create app directory
WORKDIR /app

# Copy only the required files
COPY pallet_inference_node.py inference_utils.py /app/
COPY trained_models/ /app/trained_models/

# Make Python script executable
RUN chmod +x /app/pallet_inference_node.py

# Setup entrypoint
COPY ./entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh

# Create a wrapper script to ask for model type
RUN echo '#!/bin/bash\n\
echo "Select model type to run:"\n\
echo "1) Unoptimized PyTorch models (default)"\n\
echo "2) Optimized ONNX models"\n\
read -p "Enter choice [1-2] (default: 1): " choice\n\
\n\
if [ "$choice" = "2" ]; then\n\
    echo "Starting with optimized ONNX models..."\n\
    python3 /app/pallet_inference_node.py --ros-args -p use_onnx:=true -p onnx_detection_model_path:=/app/trained_models/optimized/best_detect_fp16.onnx -p onnx_segmentation_model_path:=/app/trained_models/optimized/best_segment_fp16.onnx\n\
else\n\
    echo "Starting with unoptimized PyTorch models..."\n\
    python3 /app/pallet_inference_node.py\n\
fi\n\
' > /app/run_models.sh

RUN chmod +x /app/run_models.sh

# By default, use unoptimized PyTorch models
ENV USE_ONNX=false

ENTRYPOINT ["/entrypoint.sh"]
CMD ["/app/run_models.sh"] 