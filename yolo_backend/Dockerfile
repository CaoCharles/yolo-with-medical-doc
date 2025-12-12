# YOLO ML Backend for Medical Document Labeling
# Optimized for ARM64 (Apple Silicon M1/M2/M3)

FROM python:3.10-slim

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first for layer caching
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Download YOLOv8 pretrained weights
RUN python -c "from ultralytics import YOLO; YOLO('yolov8m.pt')"

# Copy application code
COPY model.py .
COPY _wsgi.py .

# Create weights directory
RUN mkdir -p /app/weights

# Expose port
EXPOSE 9090

# Environment variables
ENV PORT=9090
ENV LOG_LEVEL=INFO
ENV YOLO_MODEL_PATH=/app/weights/best.pt
ENV CONFIDENCE_THRESHOLD=0.25
ENV IOU_THRESHOLD=0.45

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:9090/health || exit 1

# Run the application
CMD ["gunicorn", "--bind", "0.0.0.0:9090", "--workers", "1", "--timeout", "120", "_wsgi:app"]
