
import logging
import subprocess
import tempfile
import time
from pathlib import Path

import cv2

from aerovision.config import (
    MAX_VIDEO_DIMENSION,
    MAX_VIDEO_DURATION_SECONDS,
    MAX_VIDEO_FRAMES,
)
from aerovision.inference.detector import ObjectDetector

logger = logging.getLogger(__name__)


class VideoProcessor:
    """Process a video frame by frame with an existing YOLO detector."""

    MAX_DURATION_SECONDS = float(MAX_VIDEO_DURATION_SECONDS)
    MAX_FRAMES = MAX_VIDEO_FRAMES
    MAX_DIMENSION = MAX_VIDEO_DIMENSION

    def __init__(self, detector: ObjectDetector):
        self.detector = detector

    def process(
        self,
        video_path: str | Path,
        output_path: str | Path,
    ) -> dict:
        """Process a video and return timing and output metadata."""
        video_path = Path(video_path)
        output_path = Path(output_path)

        if not video_path.is_file():
            raise FileNotFoundError(f"Video file not found: {video_path}")

        capture = cv2.VideoCapture(str(video_path))
        if not capture.isOpened():
            capture.release()
            raise ValueError("Could not open video file.")

        temporary_path = None
        writer = None

        try:
            fps = float(capture.get(cv2.CAP_PROP_FPS))
            width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
            reported_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))

            if fps <= 0 or not (1 <= width <= self.MAX_DIMENSION):
                raise ValueError("Video has invalid dimensions or FPS.")
            if not (1 <= height <= self.MAX_DIMENSION):
                raise ValueError("Video has invalid dimensions or FPS.")

            duration = reported_frames / fps if reported_frames > 0 else 0.0
            # Reject unsupported media before allocating a writer or running inference.
            if duration > self.MAX_DURATION_SECONDS:
                raise ValueError("Video exceeds the 60 second processing limit.")
            if reported_frames > self.MAX_FRAMES:
                raise ValueError("Video exceeds the 1800 frame processing limit.")

            output_path.parent.mkdir(parents=True, exist_ok=True)

            # Create a temporary MP4 for OpenCV's annotated frames.
            with tempfile.NamedTemporaryFile(
                suffix=".mp4",
                prefix=".aerovision-",
                dir=output_path.parent,
                delete=False,
            ) as temporary_file:
                temporary_path = Path(temporary_file.name)

            writer = cv2.VideoWriter(
                str(temporary_path),
                cv2.VideoWriter_fourcc(*"mp4v"),
                fps,
                (width, height),
            )

            if not writer.isOpened():
                raise RuntimeError("Could not create intermediate video.")

            processed_frames = 0
            total_detections = 0
            start_time = time.perf_counter()

            # Reuse the already-loaded model and write annotated frames in input order.
            while processed_frames < self.MAX_FRAMES:
                success, frame = capture.read()
                if not success:
                    break

                if frame.shape[1] != width or frame.shape[0] != height:
                    frame = cv2.resize(frame, (width, height))

                results = self.detector.model.predict(
                    source=frame,
                    device="cpu",
                    conf=self.detector.confidence,
                    verbose=False,
                )

                result = results[0]
                writer.write(result.plot())

                processed_frames += 1
                total_detections += len(result.boxes)

            writer.release()
            writer = None

            # Convert the intermediate video to browser-friendly H.264.
            try:
                subprocess.run(
                    [
                        "ffmpeg",
                        "-y",
                        "-i", str(temporary_path),
                        "-c:v", "libx264",
                        "-preset", "veryfast",
                        "-crf", "23",
                        "-pix_fmt", "yuv420p",
                        "-movflags", "+faststart",
                        str(output_path),
                    ],
                    check=True,
                    capture_output=True,
                    text=True,
                )
            except FileNotFoundError as exc:
                raise RuntimeError("FFmpeg is not installed or not available.") from exc
            except subprocess.CalledProcessError as exc:
                details = (exc.stderr or "").strip()
                raise RuntimeError(
                    f"FFmpeg video conversion failed: {details[-1000:]}"
                ) from exc

            if not output_path.is_file() or output_path.stat().st_size == 0:
                raise RuntimeError("FFmpeg did not produce a valid output video.")

            processing_time_ms = (time.perf_counter() - start_time) * 1000

            return {
                "total_frames": reported_frames,
                "processed_frames": processed_frames,
                "total_detections": total_detections,
                "fps": round(fps, 2),
                "processing_time_ms": round(processing_time_ms, 2),
                "output_path": str(output_path),
            }

        except Exception:
            try:
                output_path.unlink(missing_ok=True)
            except OSError:
                logger.exception("Could not remove failed video output %s", output_path.name)
            raise

        finally:
            if writer is not None:
                writer.release()

            capture.release()

            if temporary_path is not None:
                try:
                    temporary_path.unlink(missing_ok=True)
                except OSError:
                    logger.exception("Could not remove intermediate video %s", temporary_path.name)
