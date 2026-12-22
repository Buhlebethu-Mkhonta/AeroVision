# AeroVision

AeroVision is a CPU-based computer vision inference platform for uploading images and MP4 videos, running a custom VisDrone YOLO model, and reviewing annotated detections through a FastAPI web interface.

## Main Features

- Image upload and person/vehicle detection
- MP4 frame-by-frame video detection
- Annotated image and video output
- Structured detection responses with bounding boxes and confidence scores
- Prediction and processing performance measurements
- Simple browser interface for uploading, status feedback, and results
- Upload, media, dimensions, duration, and output limits
- Static serving for processed files
- Docker packaging with CPU-only dependencies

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
├── data/samples/
├── data/processed/
├── models/visdrone_person_vehicle_pilot.pt
├── Dockerfile
├── pyproject.toml
└── uv.lock
```

## Model Information

The application uses `models/visdrone_person_vehicle_pilot.pt`, a custom VisDrone-trained YOLO model:

- Class `0`: `person`
- Class `1`: `vehicle`
- Confidence threshold: `0.25`
- Runtime device: CPU

Bounding boxes use `[x1, y1, x2, y2]` image coordinates.

## Installation

Requirements: Ubuntu/Linux, Python 3.12, `uv`, and optionally Docker.

```bash
uv sync
```

## Run Locally

```bash
uv run uvicorn aerovision.api.app:app --host 0.0.0.0 --port 8000 --reload
```

Open:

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

Accepted: JPG, JPEG, PNG, BMP, and WebP. Maximum upload size: 10 MB.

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
  "annotated_image_url": "/processed/example.jpg"
}
```

### Video Detection

```http
POST /detect/video
Content-Type: multipart/form-data
```

Accepted: MP4. Maximum upload size: 100 MB. Processing limit: 60 seconds or 1,800 frames, and maximum dimensions of 1,920 pixels per side.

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
  "annotated_video_url": "/processed/example.mp4"
}
```

Processed media is available below `/processed/`.

## Testing

Run the complete suite with plugin autoload disabled as required in environments with unrelated ROS 2 pytest plugins:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run pytest tests/ -v
```

Run lint:

```bash
uv run ruff check .
```

The suite includes mocked API inference, real detector integration, real sample video processing, validation, invalid media, size limits, output creation, and static file availability tests.

## Docker

Build:

```bash
docker build -t aerovision:local .
```

Run:

```bash
docker run --rm -p 8000:8000 -v aerovision-processed:/app/data/processed aerovision:local
```

The image uses Python 3.12, CPU dependencies, and includes the custom model. Docker verification could not be completed in this environment because the Docker CLI is not installed; the Dockerfile and `.dockerignore` are provided and should be built on a Docker-enabled host.

## Performance Considerations

- The MVP performs inference synchronously on the API process.
- The YOLO model is loaded once and reused through FastAPI dependency caching.
- Video processing is frame-by-frame and does not save individual frames.
- Video limits reduce memory and CPU exhaustion risk.
- Performance depends on CPU, dimensions, duration, and Ultralytics settings.
- Recorded timings are wall-clock measurements and are not real-time throughput guarantees.

## Security and Operational Limits

- Fixed upload size limits
- Extension allowlists
- OpenCV media validation
- Temporary upload cleanup
- Video duration, frame, and dimension limits
- UUID output filenames
- No authentication or role management
- No scheduled cleanup for processed files
- No horizontal scaling or distributed queue

This MVP is not production-hardened.

## Known Limitations

- Image and video inference are synchronous.
- MP4 is the only supported video format.
- Real-time camera detection is not implemented.
- Processed files are retained locally and are not automatically deleted.
- Concurrent large uploads may consume CPU and memory.
- No authentication or authorization is included.
- Docker execution requires Docker or a compatible runtime on the host.

## Future Improvements

- Asynchronous job processing with polling or WebSockets
- Retention and cleanup policies for processed media
- Authentication and per-user workspaces
- Additional model formats and configurable class names
- Streaming progress and per-frame response events
- GPU capability as an optional deployment variant
- Object tracking and real-time camera inference
