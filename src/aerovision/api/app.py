import asyncio
import logging
import math
import os
import re
import threading
import time
from collections import defaultdict, deque
from collections.abc import Generator
from contextlib import asynccontextmanager, suppress
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Annotated, Protocol
from uuid import uuid4

import cv2
from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from aerovision.api.schemas import DetectionResponse, VideoDetectionResponse
from aerovision.config import (
    CLEANUP_INTERVAL_SECONDS,
    IMAGE_RATE_LIMIT,
    MAX_CONCURRENT_IMAGE_JOBS,
    MAX_CONCURRENT_VIDEO_JOBS,
    MAX_IMAGE_SIZE_BYTES,
    MAX_PROCESSED_STORAGE_BYTES,
    MAX_VIDEO_SIZE_BYTES,
    PROCESSED_RETENTION_HOURS,
    RATE_LIMIT_WINDOW_SECONDS,
    VIDEO_RATE_LIMIT,
)
from aerovision.inference.detector import ObjectDetector
from aerovision.inference.video_processor import VideoProcessor

# Locate the project root and YOLO model.
PROJECT_ROOT = Path(__file__).resolve().parents[3]
MODEL_PATH = Path(
    os.getenv(
        "AEROVISION_MODEL_PATH",
        str(PROJECT_ROOT / "models" / "visdrone_person_vehicle_pilot.pt"),
    )
).expanduser()

# Keep generated files under the project root so a mounted data volume can persist them.
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
STATIC_DIR = PROJECT_ROOT / "src" / "aerovision" / "api" / "static"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTENSIONS = {".mp4"}
MAX_IMAGE_SIZE = MAX_IMAGE_SIZE_BYTES
MAX_VIDEO_SIZE = MAX_VIDEO_SIZE_BYTES

_image_slots = threading.BoundedSemaphore(MAX_CONCURRENT_IMAGE_JOBS)
_video_slots = threading.BoundedSemaphore(MAX_CONCURRENT_VIDEO_JOBS)
_storage_lock = threading.Lock()
_active_outputs: set[Path] = set()
_storage_reservations: dict[Path, int] = {}
_rate_lock = threading.Lock()
_request_times: dict[tuple[str, str], deque[float]] = defaultdict(deque)


def _managed_output(path: Path) -> bool:
    return re.fullmatch(r"[0-9a-f]{32}\.(jpg|mp4)", path.name) is not None


def cleanup_processed_files(now: float | None = None) -> int:
    """Remove expired UUID-named outputs without touching in-progress files."""
    cutoff = (time.time() if now is None else now) - PROCESSED_RETENTION_HOURS * 3600
    removed = 0
    try:
        paths = list(PROCESSED_DIR.iterdir())
    except OSError:
        logger.exception("Could not inspect processed output directory during cleanup")
        return removed

    for path in paths:
        if not _managed_output(path):
            continue
        with _storage_lock:
            if path in _active_outputs:
                continue
            try:
                if path.is_file() and path.stat().st_mtime < cutoff:
                    path.unlink()
                    removed += 1
                    logger.info("Removed expired processed output %s", path.name)
            except FileNotFoundError:
                continue
            except OSError:
                logger.exception("Could not remove expired processed output %s", path.name)
    return removed


def cleanup_rate_limit_entries(now: float | None = None) -> int:
    """Remove client queues with no requests inside the active rate window."""
    cutoff = (time.monotonic() if now is None else now) - RATE_LIMIT_WINDOW_SECONDS
    with _rate_lock:
        inactive_keys = [
            key
            for key, timestamps in _request_times.items()
            if not timestamps or timestamps[-1] <= cutoff
        ]
        for key in inactive_keys:
            del _request_times[key]
    return len(inactive_keys)


def _storage_usage_locked() -> int:
    total = 0
    for path in PROCESSED_DIR.iterdir():
        if path.is_file():
            total += path.stat().st_size
    return total


def _reserve_output(path: Path, input_size: int) -> bool:
    cleanup_processed_files()
    with _storage_lock:
        try:
            used = _storage_usage_locked()
        except OSError:
            logger.exception("Could not calculate processed output storage usage")
            return False
        reserved = sum(_storage_reservations.values())
        if used + reserved + input_size > MAX_PROCESSED_STORAGE_BYTES:
            logger.warning(
                "Rejected processing job: processed storage limit would be exceeded "
                "(used=%d reserved=%d requested=%d limit=%d)",
                used,
                reserved,
                input_size,
                MAX_PROCESSED_STORAGE_BYTES,
            )
            return False
        _active_outputs.add(path)
        _storage_reservations[path] = input_size
        return True


def _output_fits_storage_limit(path: Path) -> bool:
    with _storage_lock:
        try:
            used = _storage_usage_locked()
        except OSError:
            logger.exception("Could not verify processed output storage usage")
            return False
        reserved = sum(
            amount for reserved_path, amount in _storage_reservations.items()
            if reserved_path != path
        )
        if used + reserved > MAX_PROCESSED_STORAGE_BYTES:
            logger.warning(
                "Rejected completed output: processed storage limit exceeded "
                "(used=%d reserved=%d limit=%d)",
                used,
                reserved,
                MAX_PROCESSED_STORAGE_BYTES,
            )
            return False
        return True


def _release_output(path: Path) -> None:
    with _storage_lock:
        _active_outputs.discard(path)
        _storage_reservations.pop(path, None)


def _remove_output(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError:
        logger.exception("Could not remove failed processed output %s", path.name)


def _has_output(path: Path) -> bool:
    try:
        return path.is_file() and path.stat().st_size > 0
    except OSError:
        logger.exception("Could not inspect processed output %s", path.name)
        return False


def _enforce_rate_limit(request: Request, endpoint: str, limit: int) -> None:
    client_ip = request.client.host if request.client is not None else "unknown"
    now = time.monotonic()
    key = (client_ip, endpoint)
    with _rate_lock:
        timestamps = _request_times[key]
        while timestamps and timestamps[0] <= now - RATE_LIMIT_WINDOW_SECONDS:
            timestamps.popleft()
        if len(timestamps) >= limit:
            retry_after = max(1, int(timestamps[0] + RATE_LIMIT_WINDOW_SECONDS - now))
            raise HTTPException(
                status_code=429,
                detail="Request rate limit exceeded. Try again later.",
                headers={"Retry-After": str(retry_after)},
            )
        timestamps.append(now)


def limit_image_requests(request: Request) -> None:
    _enforce_rate_limit(request, "image", IMAGE_RATE_LIMIT)


def limit_video_requests(request: Request) -> None:
    _enforce_rate_limit(request, "video", VIDEO_RATE_LIMIT)


def acquire_image_slot() -> Generator[None, None, None]:
    if not _image_slots.acquire(blocking=False):
        raise HTTPException(status_code=503, detail="Image processing capacity is full.")
    try:
        yield
    finally:
        _image_slots.release()


def acquire_video_slot() -> Generator[None, None, None]:
    if not _video_slots.acquire(blocking=False):
        raise HTTPException(status_code=503, detail="Video processing capacity is full.")
    try:
        yield
    finally:
        _video_slots.release()


async def _periodic_cleanup() -> None:
    while True:
        await asyncio.sleep(CLEANUP_INTERVAL_SECONDS)
        await asyncio.to_thread(cleanup_processed_files)
        cleanup_rate_limit_entries()


def _validate_model_path() -> None:
    if not MODEL_PATH.is_file():
        raise RuntimeError(
            f"YOLO model file not found at {MODEL_PATH}. Supply a compatible model "
            "file and set AEROVISION_MODEL_PATH, or place it at the default path "
            "models/visdrone_person_vehicle_pilot.pt. AeroVision does not download weights."
        )


@asynccontextmanager
async def lifespan(_app: FastAPI):
    if get_detector not in _app.dependency_overrides:
        _validate_model_path()
    cleanup_processed_files()
    cleanup_rate_limit_entries()
    cleanup_task = asyncio.create_task(_periodic_cleanup())
    try:
        yield
    finally:
        cleanup_task.cancel()
        with suppress(asyncio.CancelledError):
            await cleanup_task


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
    lifespan=lifespan,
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


class TemporaryUpload(Protocol):
    name: str

    def close(self) -> None: ...


def save_upload(
    file: UploadFile,
    max_size: int,
    kind: str,
) -> tuple[TemporaryUpload, int]:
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
    _rate_limit: Annotated[None, Depends(limit_image_requests)],
    _capacity: Annotated[None, Depends(acquire_image_slot)],
    detector: Annotated[ObjectDetector, Depends(get_detector)],
) -> dict:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Filename is missing.")

    extension = Path(file.filename).suffix.lower()
    if extension not in IMAGE_EXTENSIONS:
        raise HTTPException(status_code=400, detail="Unsupported image format.")

    temp_file, upload_size = save_upload(file, MAX_IMAGE_SIZE, "Image")
    output_path = None
    reserved = False
    try:
        # Decode once before inference so malformed image bytes become a client error.
        try:
            image = cv2.imread(temp_file.name)
        except Exception:
            logger.info("OpenCV rejected uploaded image data", exc_info=True)
            image = None
        if image is None:
            raise HTTPException(status_code=400, detail="Uploaded file is not a valid image.")

        output_filename = f"{uuid4().hex}.jpg"
        output_path = PROCESSED_DIR / output_filename
        if not _reserve_output(output_path, upload_size):
            raise HTTPException(status_code=503, detail="Processed output storage is full.")
        reserved = True
        try:
            results = detector.detect(temp_file.name, output_path=output_path)
        except Exception as exc:
            logger.exception("Image detection failed")
            _remove_output(output_path)
            if isinstance(exc, ValueError):
                raise HTTPException(status_code=400, detail="Uploaded image could not be processed.") from exc
            raise HTTPException(status_code=500, detail="Image detection failed.") from exc

        if not _has_output(output_path):
            logger.error("Image detector returned without a usable output file")
            _remove_output(output_path)
            raise HTTPException(status_code=500, detail="Image detection failed.")
        if not _output_fits_storage_limit(output_path):
            _remove_output(output_path)
            raise HTTPException(status_code=503, detail="Processed output storage is full.")

        results["annotated_image_url"] = f"/processed/{output_filename}"
        return results
    finally:
        if reserved and output_path is not None:
            _release_output(output_path)
        temp_file.close()


@app.post("/detect/video", response_model=VideoDetectionResponse)
def detect_video(
    file: Annotated[UploadFile, File(...)],
    _rate_limit: Annotated[None, Depends(limit_video_requests)],
    _capacity: Annotated[None, Depends(acquire_video_slot)],
    processor: Annotated[VideoProcessor, Depends(get_video_processor)],
) -> dict:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Filename is missing.")

    extension = Path(file.filename).suffix.lower()
    if extension not in VIDEO_EXTENSIONS:
        raise HTTPException(status_code=400, detail="Unsupported video format. Use MP4.")

    temp_file, upload_size = save_upload(file, MAX_VIDEO_SIZE, "Video")
    output_path = None
    reserved = False
    try:
        # Check container metadata before starting the more expensive frame-by-frame inference.
        capture = None
        try:
            capture = cv2.VideoCapture(temp_file.name)
            if not capture.isOpened():
                raise HTTPException(status_code=400, detail="Uploaded file is not a valid video.")

            fps = float(capture.get(cv2.CAP_PROP_FPS))
            width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
            frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        except cv2.error as exc:
            logger.info("OpenCV rejected uploaded video data", exc_info=True)
            raise HTTPException(status_code=400, detail="Uploaded file is not a valid video.") from exc
        finally:
            if capture is not None:
                capture.release()

        if not math.isfinite(fps) or fps <= 0 or width <= 0 or height <= 0 or frame_count < 1:
            raise HTTPException(status_code=400, detail="Video metadata is invalid.")
        if frame_count / fps > VideoProcessor.MAX_DURATION_SECONDS:
            raise HTTPException(status_code=413, detail="Video exceeds the configured duration limit.")
        if frame_count < 1 or frame_count > VideoProcessor.MAX_FRAMES:
            raise HTTPException(status_code=413, detail="Video exceeds the configured frame limit.")
        if max(width, height) > VideoProcessor.MAX_DIMENSION:
            raise HTTPException(status_code=413, detail="Video exceeds the configured dimension limit.")

        output_filename = f"{uuid4().hex}.mp4"
        output_path = PROCESSED_DIR / output_filename
        if not _reserve_output(output_path, upload_size):
            raise HTTPException(status_code=503, detail="Processed output storage is full.")
        reserved = True
        try:
            results = processor.process(temp_file.name, output_path)
        except ValueError as exc:
            logger.info("Video rejected during processing: %s", exc)
            _remove_output(output_path)
            raise HTTPException(status_code=400, detail="Uploaded video could not be processed.") from exc
        except Exception as exc:
            logger.exception("Video detection failed")
            _remove_output(output_path)
            raise HTTPException(status_code=500, detail="Video detection failed.") from exc

        if not _has_output(output_path):
            logger.error("Video processor returned without a usable output file")
            _remove_output(output_path)
            raise HTTPException(status_code=500, detail="Video detection failed.")
        if not _output_fits_storage_limit(output_path):
            _remove_output(output_path)
            raise HTTPException(status_code=503, detail="Processed output storage is full.")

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
        if reserved and output_path is not None:
            _release_output(output_path)
        temp_file.close()
