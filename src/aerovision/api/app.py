from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Annotated
from uuid import uuid4

import cv2
from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from aerovision.api.schemas import DetectionResponse, VideoDetectionResponse
from aerovision.inference.detector import ObjectDetector
from aerovision.inference.video_processor import VideoProcessor

# Locate the project root and YOLO model.
PROJECT_ROOT = Path(__file__).resolve().parents[3]
MODEL_PATH = PROJECT_ROOT / "models" / "visdrone_person_vehicle_pilot.pt"

# Keep generated files under the project root so a mounted data volume can persist them.
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
STATIC_DIR = PROJECT_ROOT / "src" / "aerovision" / "api" / "static"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTENSIONS = {".mp4"}
MAX_IMAGE_SIZE = 10 * 1024 * 1024  # 10 MB
MAX_VIDEO_SIZE = 100 * 1024 * 1024  # 100 MB


# Load the model once when the API application starts.
@lru_cache
def get_detector() -> ObjectDetector:
    return ObjectDetector(model_path=MODEL_PATH)


def get_video_processor(
    detector: Annotated[ObjectDetector, Depends(get_detector)],
) -> VideoProcessor:
    return VideoProcessor(detector)


app = FastAPI(
    title="AeroVision API",
    description="CPU-based YOLO object detection for images and videos.",
    version="0.2.0",
)

app.mount(
    "/processed",
    StaticFiles(directory=PROCESSED_DIR),
    name="processed",
)
app.mount(
    "/static",
    StaticFiles(directory=STATIC_DIR),
    name="static",
)


@app.get("/", include_in_schema=False)
def web_interface() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health_check() -> dict:
    return {"status": "healthy", "service": "AeroVision API is running."}


def save_upload(file: UploadFile, max_size: int, kind: str) -> tuple[NamedTemporaryFile, int]:
    suffix = Path(file.filename or "").suffix.lower()
    temp_file = NamedTemporaryFile(suffix=suffix)  # noqa: SIM115
    total_size = 0

    try:
        # Chunked reads let the API stop at the size limit without loading the full upload into memory.
        while chunk := file.file.read(1024 * 1024):
            total_size += len(chunk)
            if total_size > max_size:
                temp_file.close()
                limit_mb = max_size // (1024 * 1024)
                raise HTTPException(
                    status_code=413,
                    detail=f"{kind} exceeds the {limit_mb} MB upload limit.",
                )
            temp_file.write(chunk)
        temp_file.flush()
        return temp_file, total_size
    except Exception:
        temp_file.close()
        raise


@app.post("/detect", response_model=DetectionResponse)
def detect_image(
    file: Annotated[UploadFile, File(...)],
    detector: Annotated[ObjectDetector, Depends(get_detector)],
) -> dict:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Filename is missing.")

    extension = Path(file.filename).suffix.lower()
    if extension not in IMAGE_EXTENSIONS:
        raise HTTPException(status_code=400, detail="Unsupported image format.")

    temp_file, _ = save_upload(file, MAX_IMAGE_SIZE, "Image")
    try:
        # Decode once before inference so malformed image bytes become a client error.
        image = cv2.imread(temp_file.name)
        if image is None:
            raise HTTPException(status_code=400, detail="Uploaded file is not a valid image.")

        output_filename = f"{uuid4().hex}.jpg"
        output_path = PROCESSED_DIR / output_filename
        try:
            results = detector.detect(temp_file.name, output_path=output_path)
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail="Image detection failed.") from exc

        results["annotated_image_url"] = f"/processed/{output_filename}"
        return results
    finally:
        temp_file.close()


@app.post("/detect/video", response_model=VideoDetectionResponse)
def detect_video(
    file: Annotated[UploadFile, File(...)],
    processor: Annotated[VideoProcessor, Depends(get_video_processor)],
) -> dict:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Filename is missing.")

    extension = Path(file.filename).suffix.lower()
    if extension not in VIDEO_EXTENSIONS:
        raise HTTPException(status_code=400, detail="Unsupported video format. Use MP4.")

    temp_file, _ = save_upload(file, MAX_VIDEO_SIZE, "Video")
    try:
        # Check container metadata before starting the more expensive frame-by-frame inference.
        capture = cv2.VideoCapture(temp_file.name)
        if not capture.isOpened():
            capture.release()
            raise HTTPException(status_code=400, detail="Uploaded file is not a valid video.")

        fps = float(capture.get(cv2.CAP_PROP_FPS))
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        capture.release()

        if fps <= 0 or width <= 0 or height <= 0:
            raise HTTPException(status_code=400, detail="Video metadata is invalid.")
        if frame_count / fps > VideoProcessor.MAX_DURATION_SECONDS:
            raise HTTPException(status_code=413, detail="Video exceeds the 60 second processing limit.")

        output_filename = f"{uuid4().hex}.mp4"
        output_path = PROCESSED_DIR / output_filename
        try:
            results = processor.process(temp_file.name, output_path)
        except (ValueError, RuntimeError) as exc:
            output_path.unlink(missing_ok=True)
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            output_path.unlink(missing_ok=True)
            raise HTTPException(status_code=500, detail="Video detection failed.") from exc

        return {
            "total_frames": results["total_frames"],
            "processed_frames": results["processed_frames"],
            "total_detections": results["total_detections"],
            "fps": results["fps"],
            "processing_time_ms": results["processing_time_ms"],
            "width": width,
            "height": height,
            "annotated_video_url": f"/processed/{output_filename}",
        }
    finally:
        temp_file.close()
