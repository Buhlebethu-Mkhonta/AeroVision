from pathlib import Path
from tempfile import NamedTemporaryFile

from functools import lru_cache
from fastapi import Depends

from uuid import uuid4
from fastapi.staticfiles import StaticFiles

import cv2
from fastapi import FastAPI, File, HTTPException, UploadFile

from aerovision.inference.detector import ObjectDetector
from aerovision.api.schemas import DetectionResponse


# Locate the project root and YOLO model.
PROJECT_ROOT = Path(__file__).resolve().parents[3]
MODEL_PATH = PROJECT_ROOT / "models" / "visdrone_person_vehicle_pilot.pt"

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# Load the model once when the API application starts.
@lru_cache
def get_detector() -> ObjectDetector:
    return ObjectDetector(model_path=MODEL_PATH)

app = FastAPI(
    title="AeroVision API",
    description="Computer vision inference platform for image and video object detection.",
    version="0.1.0",
)

app.mount(
    "/processed",
    StaticFiles(directory=PROCESSED_DIR),
    name="processed",
)

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
MAX_UPLOAD_SIZE = 10 * 1024 * 1024  # 10 MB


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "service": "AeroVision API is running.",
    }


@app.post("/detect",response_model=DetectionResponse)
def detect_image(
    file: UploadFile = File(...),
    detector: ObjectDetector = Depends(get_detector),
):
    # Validate the uploaded file extension.
    if not file.filename:
        raise HTTPException(status_code=400, detail="Filename is missing.")

    extension = Path(file.filename).suffix.lower()

    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Unsupported image format.",
        )

    # Save the upload temporarily and enforce a size limit.
    with NamedTemporaryFile(suffix=extension) as temp_file:
        total_size = 0

        while chunk := file.file.read(1024 * 1024):
            total_size += len(chunk)

            if total_size > MAX_UPLOAD_SIZE:
                raise HTTPException(
                    status_code=413,
                    detail="Image exceeds the 10 MB upload limit.",
                )

            temp_file.write(chunk)

        temp_file.flush()

        # Check that the uploaded file contains a readable image.
        image = cv2.imread(temp_file.name)

        if image is None:
            raise HTTPException(
                status_code=400,
                detail="Uploaded file is not a valid image.",
            )

        # Run object detection.
        output_filename = f"{uuid4().hex}.jpg"
        output_path = PROCESSED_DIR / output_filename

        results = detector.detect(
            temp_file.name,
            output_path=output_path,
        )

        results["annotated_image_url"] = f"/processed/{output_filename}"

    return results
