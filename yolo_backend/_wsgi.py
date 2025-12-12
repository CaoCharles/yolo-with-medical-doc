"""
WSGI Entry Point for YOLO ML Backend

This module initializes the Flask application for the Label Studio ML Backend.
"""

import os
import logging
from label_studio_ml.api import init_app
from model import YOLOMedicalBackend

# Configure logging
logging.basicConfig(
    level=os.getenv('LOG_LEVEL', 'INFO'),
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Initialize the ML Backend app
_model = YOLOMedicalBackend()
app = init_app(model_class=YOLOMedicalBackend)

if __name__ == '__main__':
    # Run development server
    port = int(os.getenv('PORT', 9090))
    logger.info(f"Starting YOLO ML Backend on port {port}")
    app.run(host='0.0.0.0', port=port, debug=False)
