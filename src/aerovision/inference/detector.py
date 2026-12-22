
from pathlib import Path
import time

from ultralytics import YOLO


class ObjectDetector:
    """Loads a YOLO model and performs object detection."""

    def __init__(self, model_path: str | Path, confidence: float = 0.25):
        self.model_path = Path(model_path)
        self.confidence = confidence

        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"Model file not found: {self.model_path}"
            )

        self.model = YOLO(str(self.model_path))

    def detect(self, 
               image_path: str | Path,
               output_path:str | Path | None = None) -> dict:
        """Run object detection on an image."""

        image_path = Path(image_path)

        if not image_path.is_file():
            raise FileNotFoundError(
                f"Image file not found: {image_path}"
            )

        start_time = time.perf_counter()

        results = self.model.predict(
            source=str(image_path),
            device="cpu",
            conf=self.confidence,
            verbose=False,
        )

        prediction_time_ms = (
            time.perf_counter() - start_time
        ) * 1000

        result = results[0]

        if output_path is not None:
            result.save(filename=str(output_path))

        detections = []

        for box in result.boxes:
            class_id = int(box.cls[0])

            detections.append({
                "class_id": class_id,
                "class_name": self.model.names[class_id],
                "confidence": float(box.conf[0]),
                "bounding_box": [
                    float(value) for value in box.xyxy[0]
                ],
            })

        return {
            "detections": detections,
            "total_detections": len(detections),
            "prediction_time_ms": round(prediction_time_ms, 2),
        }
