import time
from pathlib import Path

import cv2
from ultralytics import YOLO


class ObjectDetector:
    """Loads a YOLO model and performs CPU object detection."""

    def __init__(self, model_path: str | Path, confidence: float = 0.25):
        self.model_path = Path(model_path)
        self.confidence = confidence

        if not 0.0 <= confidence <= 1.0:
            raise ValueError("Confidence must be between 0 and 1.")
        if not self.model_path.is_file():
            raise FileNotFoundError(f"Model file not found: {self.model_path}")

        self.model = YOLO(str(self.model_path))

    def detect(
        self,
        image_path: str | Path,
        output_path: str | Path | None = None,
    ) -> dict:
        """Run detection on an image and optionally save an annotated copy."""
        image_path = Path(image_path)
        if not image_path.is_file():
            raise FileNotFoundError(f"Image file not found: {image_path}")

        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError("Image file could not be decoded.")

        start_time = time.perf_counter()
        # Time only the model prediction, not image decoding or output serialization.
        results = self.model.predict(
            source=str(image_path),
            device="cpu",
            conf=self.confidence,
            verbose=False,
        )
        prediction_time_ms = (time.perf_counter() - start_time) * 1000
        result = results[0]

        if output_path is not None:
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            result.save(filename=str(output_path))

        detections = []
        for box in result.boxes:
            class_id = int(box.cls[0].item())
            # Convert model tensors into plain Python values for JSON serialization.
            detections.append(
                {
                    "class_id": class_id,
                    "class_name": str(self.model.names[class_id]),
                    "confidence": float(box.conf[0].item()),
                    "bounding_box": [
                        float(value) for value in box.xyxy[0].tolist()
                    ],
                }
            )

        return {
            "detections": detections,
            "total_detections": len(detections),
            "prediction_time_ms": round(prediction_time_ms, 2),
        }
