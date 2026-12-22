
import time
from pathlib import Path

import cv2

from aerovision.inference.detector import ObjectDetector


class VideoProcessor:
    """Processes video files using an existing object detector."""

    def __init__(self, detector: ObjectDetector):
        self.detector = detector

    def process(
        self,
        video_path: str | Path,
        output_path: str | Path,
    ) -> dict:
        video_path = Path(video_path)
        output_path = Path(output_path)

        if not video_path.is_file():
            raise FileNotFoundError(
                f"Video file not found: {video_path}"
            )

        capture = cv2.VideoCapture(str(video_path))

        if not capture.isOpened():
            raise ValueError("Could not open video file.")

        fps = capture.get(cv2.CAP_PROP_FPS)
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))

        if fps <= 0 or width <= 0 or height <= 0:
            capture.release()
            raise ValueError("Video has invalid properties.")

        output_path.parent.mkdir(parents=True, exist_ok=True)

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(
            str(output_path),
            fourcc,
            fps,
            (width, height),
        )

        if not writer.isOpened():
            capture.release()
            raise RuntimeError("Could not create output video.")

        processed_frames = 0
        total_detections = 0
        start_time = time.perf_counter()

        try:
            while True:
                success, frame = capture.read()

                if not success:
                    break

                results = self.detector.model.predict(
                    source=frame,
                    device="cpu",
                    conf=self.detector.confidence,
                    verbose=False,
                )

                result = results[0]
                annotated_frame = result.plot()

                writer.write(annotated_frame)

                processed_frames += 1
                total_detections += len(result.boxes)

        finally:
            capture.release()
            writer.release()

        processing_time_ms = (
            time.perf_counter() - start_time
        ) * 1000

        return {
            "total_frames": total_frames,
            "processed_frames": processed_frames,
            "total_detections": total_detections,
            "fps": fps,
            "processing_time_ms": round(processing_time_ms, 2),
            "output_path": str(output_path),
        }
