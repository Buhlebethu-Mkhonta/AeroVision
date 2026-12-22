# AeroVision

AeroVision is a CPU-based computer vision inference application. Upload an image or MP4 video through its browser interface, run the included VisDrone-trained YOLO model, and review the annotated output and detection metrics.

## Main Features

- Image upload and person/vehicle detection
- MP4 frame-by-frame video detection
- Annotated image and video output
- Structured detection responses with bounding boxes and confidence scores
- Prediction and processing performance measurements
- Simple browser interface for uploading, status feedback, and results
- Upload, media, dimensions, duration, and output limits
- Static serving for processed files
- Docker packaging with CPU-only PyTorch dependencies and FFmpeg for video output

## Technology Stack

- Python 3.12
- FastAPI and Pydantic
- Ultralytics YOLO and PyTorch CPU
- OpenCV
- Uvicorn
- pytest and Ruff
- Vanilla HTML, CSS, and JavaScript
- Docker
- `uv` dependency management

## Current Scope

The repository includes the FastAPI service, browser interface, pretrained model, sample image and video, API and inference tests, and a Docker image definition. Model training is not part of this application. Inference runs synchronously on the CPU in the API process, so each request remains open until processing finishes.

## Architecture

```mermaid
flowchart LR
    UI[Browser Web Interface] -->|Multipart upload| API[FastAPI API]
    API -->|Image| DETECTOR[ObjectDetector]
    API -->|Video| VIDEO[VideoProcessor]
    DETECTOR -->|CPU inference| YOLO[VisDrone YOLO Model]
    VIDEO -->|Reuse model| YOLO
    DETECTOR --> ANNOTATED[Processed Images]
    VIDEO --> ANNOTATED
    ANNOTATED -->|Static files| API
    API -->|JSON and media URLs| UI
```

## Repository Structure

```text
AeroVision/
├── src/aerovision/
│   ├── api/
│   │   ├── app.py
│   │   ├── schemas.py
│   │   └── static/
│   │       ├── index.html
│   │       ├── styles.css
│   │       └── app.js
│   └── inference/
│       ├── detector.py
│       └── video_processor.py
├── tests/
├── data/
│   ├── samples/       # Small inputs used by examples and tests
│   └── processed/     # Generated annotated media
├── models/visdrone_person_vehicle_pilot.pt
├── Dockerfile
├── pyproject.toml
└── uv.lock
```

## Model Information

The application loads `models/visdrone_person_vehicle_pilot.pt` once and reuses it for image and video requests. It is a custom VisDrone-trained YOLO model:

- Class `0`: `person`
- Class `1`: `vehicle`
- Confidence threshold: `0.25`
- Runtime device: CPU

Bounding boxes use `[x1, y1, x2, y2]` image coordinates.

## Installation

Requirements: Python 3.12 and `uv`. Docker is optional for containerized runs.

```bash
uv sync
```

## Run Locally

```bash
uv run uvicorn aerovision.api.app:app --host 0.0.0.0 --port 8000 --reload
```

The first launch may take time while the model and inference libraries initialize. Open:

- Web interface: `http://localhost:8000/`
- API documentation: `http://localhost:8000/docs`
- Health check: `http://localhost:8000/health`

## API Endpoints

### Health

```http
GET /health
```

### Image Detection

```http
POST /detect
Content-Type: multipart/form-data
```

Accepted extensions: JPG, JPEG, PNG, BMP, and WebP. Maximum upload size: 10 MiB. The API validates the extension and decodes the uploaded image before inference.

Example:

```bash
curl -F "file=@data/samples/test_image.jpg" http://localhost:8000/detect
```

Example response:

```json
{
  "detections": [
    {
      "class_id": 1,
      "class_name": "vehicle",
      "confidence": 0.9300,
      "bounding_box": [795.87, 454.36, 844.75, 562.64]
    }
  ],
  "total_detections": 1,
  "prediction_time_ms": 2605.1,
  "annotated_image_url": "/processed/<generated-filename>.jpg"
}
```

### Video Detection

```http
POST /detect/video
Content-Type: multipart/form-data
```

Accepted extension: MP4. Maximum upload size: 100 MiB. Videos are limited to 60 seconds, 1,800 frames, and 1,920 pixels on each side. Each frame is annotated, then FFmpeg converts the result to browser-friendly H.264 MP4. The conversion requires FFmpeg on the host; it is installed in the provided Docker image.

Example:

```bash
curl -F "file=@data/samples/test_video.mp4" http://localhost:8000/detect/video
```

Example response:

```json
{
  "total_frames": 3,
  "processed_frames": 3,
  "total_detections": 37,
  "fps": 1.0,
  "processing_time_ms": 871.93,
  "width": 640,
  "height": 360,
  "annotated_video_url": "/processed/<generated-filename>.mp4"
}
```

Generated outputs use random filenames and are served below `/processed/`. They are written to `data/processed/` and are not automatically deleted. In Docker, mount a persistent volume at `/app/data/processed` to retain results across container replacement.

## Testing

Run the complete suite with plugin autoload disabled as required in environments with unrelated ROS 2 pytest plugins:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run pytest tests/ -v
```

Run lint:

```bash
uv run ruff check .
```

The suite includes mocked API inference, a real model/image integration test, sample-video processing, request validation, invalid media, upload size limits, output creation, and static result retrieval. The detector integration test loads the model and can take longer than the API tests.

## Docker

Build:

```bash
docker build -t aerovision:local .
```

Run:

```bash
docker run --rm -p 8000:8000 -v aerovision-processed:/app/data/processed aerovision:local
```

The image uses Python 3.12, installs CPU dependencies and FFmpeg, and includes the custom model and application. The processed-media volume keeps generated files outside the container's writable layer.

## Performance Considerations

- The MVP performs inference synchronously on the API process.
- The YOLO model is loaded once and reused through FastAPI dependency caching.
- Video processing is frame-by-frame and does not save individual frames.
- Upload limits, a 60-second duration cap, an 1,800-frame cap, and 1,920-pixel dimension caps reduce resource exhaustion risk.
- Performance depends on CPU, dimensions, duration, and Ultralytics settings.
- Recorded timings are wall-clock measurements and are not real-time throughput guarantees.

## Security and Operational Limits

- Fixed upload size limits
- Extension allowlists
- OpenCV media validation
- Temporary upload cleanup
- Video duration, frame, and dimension limits
- UUID output filenames
- No authentication, authorization, or role management
- No scheduled cleanup for processed files
- No horizontal scaling or distributed queue

This MVP is not production-hardened. Do not expose it to untrusted users without adding authentication, request/concurrency controls, output retention, and deployment monitoring.

## Known Limitations

- Image and video inference are synchronous.
- MP4 is the only supported video format.
- Real-time camera detection is not implemented.
- Processed files are retained locally and are not automatically deleted.
- Concurrent large uploads may consume CPU and memory.
- No authentication or authorization is included; the API is intended for trusted or private use as-is.
- Docker execution requires Docker or a compatible runtime on the host.

## Future Improvements

- Asynchronous job processing with polling or WebSockets
- Retention and cleanup policies for processed media
- Authentication and per-user workspaces
- Additional model formats and configurable class names
- Streaming progress and per-frame response events
- GPU capability as an optional deployment variant
- Object tracking and real-time camera inference
