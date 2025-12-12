"""
YOLO ML Backend for Label Studio
Medical Document Labeling System

This module implements a Label Studio ML Backend using YOLOv8 for automatic
object detection on medical documents.
"""

import os
import logging
from typing import List, Dict, Any, Optional
from urllib.parse import urlparse

from label_studio_ml.model import LabelStudioMLBase
from ultralytics import YOLO
import requests
from PIL import Image
from io import BytesIO

# Configure logging
logging.basicConfig(level=os.getenv('LOG_LEVEL', 'INFO'))
logger = logging.getLogger(__name__)

# Medical document labeling classes
LABEL_CLASSES = [
    'hospital_name',
    'patient_name',
    'diagnosis',
    'date_field',
    'amount',
    'doctor_signature',
    'stamp',
    'table'
]

# Label colors for visualization
LABEL_COLORS = {
    'hospital_name': '#3B82F6',
    'patient_name': '#EF4444',
    'diagnosis': '#10B981',
    'date_field': '#F59E0B',
    'amount': '#8B5CF6',
    'doctor_signature': '#EC4899',
    'stamp': '#06B6D4',
    'table': '#84CC16'
}


class YOLOMedicalBackend(LabelStudioMLBase):
    """
    YOLO-based ML Backend for medical document labeling.
    
    Supports automatic detection of:
    - Hospital names
    - Patient names
    - Diagnosis content
    - Date fields
    - Amounts
    - Doctor signatures
    - Stamps
    - Tables
    """
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        
        # Model configuration
        self.model_path = os.getenv('YOLO_MODEL_PATH', '/app/weights/yolov8m.pt')
        self.confidence_threshold = float(os.getenv('CONFIDENCE_THRESHOLD', '0.25'))
        self.iou_threshold = float(os.getenv('IOU_THRESHOLD', '0.45'))
        
        # Label Studio configuration
        self.label_studio_url = os.getenv('LABEL_STUDIO_URL', 'http://label-studio:8080')
        self.api_key = os.getenv('LABEL_STUDIO_API_KEY', '')
        
        # Initialize model
        self.model = self._load_model()
        
        logger.info(f"YOLOMedicalBackend initialized")
        logger.info(f"Model path: {self.model_path}")
        logger.info(f"Confidence threshold: {self.confidence_threshold}")
        logger.info(f"Classes: {LABEL_CLASSES}")
    
    def _load_model(self) -> Optional[YOLO]:
        """Load YOLO model from weights file."""
        try:
            if os.path.exists(self.model_path):
                logger.info(f"Loading custom model from {self.model_path}")
                model = YOLO(self.model_path)
            else:
                # Use pretrained model as fallback
                logger.warning(f"Custom model not found at {self.model_path}")
                logger.info("Loading pretrained YOLOv8m model")
                model = YOLO('yolov8m.pt')
            
            return model
        except Exception as e:
            logger.error(f"Failed to load YOLO model: {e}")
            return None
    
    def _get_image_from_task(self, task: Dict[str, Any]) -> Optional[Image.Image]:
        """
        Download image from Label Studio task.
        
        Handles both local file paths and URLs.
        """
        try:
            image_url = task.get('data', {}).get('image', '')
            
            if not image_url:
                logger.error("No image URL found in task")
                return None
            
            # Handle local file path
            if image_url.startswith('/data/'):
                # Map to local filesystem
                local_path = image_url.replace('/data/', '/label-studio/data/')
                if os.path.exists(local_path):
                    logger.info(f"Loading image from local path: {local_path}")
                    return Image.open(local_path)
            
            # Handle URL (Label Studio internal or external)
            if image_url.startswith('http'):
                full_url = image_url
            else:
                full_url = f"{self.label_studio_url}{image_url}"
            
            logger.info(f"Downloading image from: {full_url}")
            
            headers = {}
            if self.api_key:
                headers['Authorization'] = f'Token {self.api_key}'
            
            response = requests.get(full_url, headers=headers, timeout=30)
            response.raise_for_status()
            
            return Image.open(BytesIO(response.content))
            
        except Exception as e:
            logger.error(f"Failed to get image from task: {e}")
            return None
    
    def predict(self, tasks: List[Dict], context: Optional[Dict] = None, **kwargs) -> List[Dict]:
        """
        Run YOLO inference on the input tasks.
        
        Args:
            tasks: List of Label Studio tasks containing image data
            context: Optional context information
            
        Returns:
            ModelResponse containing predictions for each task
        """
        predictions = []
        
        for task in tasks:
            task_id = task.get('id', 'unknown')
            logger.info(f"Processing task {task_id}")
            
            # Get image from task
            image = self._get_image_from_task(task)
            
            if image is None:
                logger.warning(f"Could not load image for task {task_id}")
                predictions.append({
                    'result': [],
                    'model_version': self._get_model_version()
                })
                continue
            
            # Run YOLO inference
            try:
                result_annotations = self._run_inference(image)
                predictions.append({
                    'result': result_annotations,
                    'model_version': self._get_model_version()
                })
                logger.info(f"Task {task_id}: Found {len(result_annotations)} objects")
            except Exception as e:
                logger.error(f"Inference failed for task {task_id}: {e}")
                predictions.append({
                    'result': [],
                    'model_version': self._get_model_version()
                })
        
        return predictions
    
    def _run_inference(self, image: Image.Image) -> List[Dict[str, Any]]:
        """
        Run YOLO inference on a single image.
        
        Args:
            image: PIL Image object
            
        Returns:
            List of annotation results in Label Studio format
        """
        if self.model is None:
            logger.error("Model not loaded")
            return []
        
        # Get image dimensions for coordinate conversion
        img_width, img_height = image.size
        
        # Run inference
        results = self.model.predict(
            source=image,
            conf=self.confidence_threshold,
            iou=self.iou_threshold,
            verbose=False
        )
        
        annotations = []
        
        for result in results:
            boxes = result.boxes
            
            if boxes is None or len(boxes) == 0:
                continue
            
            for i, box in enumerate(boxes):
                # Get box coordinates (xyxy format)
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                confidence = float(box.conf[0])
                class_id = int(box.cls[0])
                
                # Map class ID to label name
                # For pretrained model, use generic mapping
                if class_id < len(LABEL_CLASSES):
                    label_name = LABEL_CLASSES[class_id]
                else:
                    # For pretrained COCO model, map to closest medical label
                    label_name = self._map_coco_to_medical(class_id)
                
                # Convert to Label Studio percentage format
                x_percent = (x1 / img_width) * 100
                y_percent = (y1 / img_height) * 100
                width_percent = ((x2 - x1) / img_width) * 100
                height_percent = ((y2 - y1) / img_height) * 100
                
                annotation = {
                    'id': f'pred_{i}',
                    'type': 'rectanglelabels',
                    'from_name': 'label',
                    'to_name': 'image',
                    'original_width': img_width,
                    'original_height': img_height,
                    'value': {
                        'x': x_percent,
                        'y': y_percent,
                        'width': width_percent,
                        'height': height_percent,
                        'rotation': 0,
                        'rectanglelabels': [label_name]
                    },
                    'score': confidence
                }
                
                annotations.append(annotation)
        
        return annotations
    
    def _map_coco_to_medical(self, coco_class_id: int) -> str:
        """
        Map COCO class IDs to medical document labels.
        
        This is a fallback for when using pretrained COCO models
        before fine-tuning on medical documents.
        """
        # For demo purposes, return a default label
        # In production, this should be replaced with a fine-tuned model
        return 'table'
    
    def _get_model_version(self) -> str:
        """Get current model version string."""
        if os.path.exists(self.model_path):
            return f"yolov8-medical-custom"
        return "yolov8m-pretrained"
    
    def fit(self, event, data, **kwargs):
        """
        Handle training events (for active learning).
        
        This method is called when annotations are submitted.
        Can be used to trigger model retraining.
        """
        logger.info(f"Received training event: {event}")
        # Training logic can be implemented here for active learning
        pass
