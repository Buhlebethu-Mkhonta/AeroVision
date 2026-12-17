from pathlib import Path
import time

from ultralytics import YOLO

class ObjectDetector:
    """
    Load model and perform object detection on images using YOLO
    """

    def __init__(self,model_path: str | Path, confidence:float = 0.25):
        self.model_path = model_path
        self.confidence = confidence

        if not

        """
        Initialize the ObjectDetector with a YOLO model.

        Args:
            model_path (str): Path to the trained YOLO model.
        """
        self.model_path = model_path
        self.model = YOLO(self.model_path)
        print('Model loaded successfully')
        print('Task:', self.model.task)
        print('Classes:', self.model.names)
        print('Number of classes:', len(self.model.names))