# AeroVision

AeroVision is a CPU-based computer vision inference application. Upload an image or MP4 video through its browser interface, run a compatible YOLO model supplied separately, and review the annotated output and detection metrics.

## Main Features

- Image upload and person/vehicle detection
- MP4 frame-by-frame video detection
- Annotated image and video output
- Structured detection responses with bounding boxes and confidence scores
- Prediction and processing performance measurements
- Simple browser interface for uploading, status feedback, and results
- Upload, media, dimensions, duration, and output limits
- Static serving for processed files
- Processed-output retention and storage limits
- Single-process inference concurrency and per-client rate controls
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

The repository includes the FastAPI service, browser interface, sample image and video, API and inference tests, and a Docker image definition. Model weights are not distributed while redistribution permissions remain unverified. Model training is not part of this application. Inference runs synchronously on the CPU in the API process, so each request remains open until processing finishes.

## Architecture

```mermaid
flowchart LR
    UI[Browser Web Interface] -->|Multipart upload| API[FastAPI API]
    API -->|Image| DETECTOR[ObjectDetector]
    API -->|Video| VIDEO[VideoProcessor]
    DETECTOR -->|CPU inference| YOLO[User-supplied YOLO Model]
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
├── models/                  # Local, separately obtained model weights
├── Dockerfile
├── pyproject.toml
└── uv.lock
```

## Model Information

The application loads a compatible model once per process and reuses it for image and video requests. The default local path is `models/visdrone_person_vehicle_pilot.pt`, but that weight file is not tracked or distributed. Place a model you are authorized to use at that path, or set `AEROVISION_MODEL_PATH` to its path. No model is downloaded automatically.

The existing model was described as VisDrone-trained; its ownership and redistribution rights remain unverified. See [LICENSING_REVIEW.md](LICENSING_REVIEW.md) before redistributing any model. The expected classes are:

- Class `0`: `person`
- Class `1`: `vehicle`
- Confidence threshold: `0.25`
- Runtime device: CPU

Bounding boxes use `[x1, y1, x2, y2]` image coordinates. The detector integration tests run when a model file is available and skip with a reason when it is not.

## Installation

Requirements: Python 3.12 and `uv`. Docker is optional for containerized runs.

```bash
uv sync
```

Obtain a compatible model separately and place it at `models/visdrone_person_vehicle_pilot.pt`, or configure `AEROVISION_MODEL_PATH` with the model's path. For example:

```bash
export AEROVISION_MODEL_PATH=/absolute/path/to/your-compatible-model.pt
```

## Run Locally

```bash
uv run uvicorn aerovision.api.app:app --host 127.0.0.1 --port 8000 --reload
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

Generated outputs use random filenames and are served below `/processed/`. UUID-named generated images and videos are removed after 24 hours by default; cleanup runs at startup, hourly, and before storage admission. The default processed-output cap is 1 GiB. See the operational configuration table for settings.

## Operational Configuration

The service reads the following environment variables at startup. Values must be positive integers. `.env.example` lists the defaults; the application does not load dotenv files itself. Export the variables in the process environment or pass an env file through the deployment runtime.

| Variable | Default | Purpose |
| --- | ---: | --- |
| `AEROVISION_MODEL_PATH` | `models/visdrone_person_vehicle_pilot.pt` | Path to a separately supplied compatible YOLO model |
| `AEROVISION_MAX_IMAGE_SIZE_MB` | 10 | Maximum image upload size |
| `AEROVISION_MAX_VIDEO_SIZE_MB` | 100 | Maximum video upload size |
| `AEROVISION_MAX_VIDEO_DURATION_SECONDS` | 60 | Maximum video duration |
| `AEROVISION_MAX_VIDEO_FRAMES` | 1800 | Maximum reported and processed frame count |
| `AEROVISION_MAX_VIDEO_DIMENSION` | 1920 | Maximum width or height |
| `AEROVISION_PROCESSED_RETENTION_HOURS` | 24 | Age after which UUID-named outputs are eligible for cleanup |
| `AEROVISION_MAX_PROCESSED_STORAGE_MB` | 1024 | Maximum processed-directory storage |
| `AEROVISION_CLEANUP_INTERVAL_SECONDS` | 3600 | Periodic cleanup interval |
| `AEROVISION_MAX_CONCURRENT_IMAGE_JOBS` | 2 | Simultaneous image inference jobs |
| `AEROVISION_MAX_CONCURRENT_VIDEO_JOBS` | 1 | Simultaneous video processing jobs |
| `AEROVISION_IMAGE_RATE_LIMIT` | 10 | Image requests per client IP and window |
| `AEROVISION_VIDEO_RATE_LIMIT` | 3 | Video requests per client IP and window |
| `AEROVISION_RATE_LIMIT_WINDOW_SECONDS` | 60 | Rate-limit window duration |

Rate limits use the direct TCP peer address and deliberately ignore forwarded-IP headers. In-memory rate counters and semaphores only protect one application process; they do not coordinate across workers, replicas, or restarts. Configure one worker for these local controls to have their stated effect.

Storage admission reserves the upload byte size before processing and then checks the exact output size before returning a URL. An output that would exceed the cap is deleted and the request fails with 503. The reservation is an estimate, so temporary intermediate files may cause brief disk usage above the cap during processing. The service does not delete recent results to make room. Cleanup only removes expired direct-child files named as generated UUID `.jpg` or `.mp4` outputs; manually named files are left untouched.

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

Run (model weights must be supplied separately):

```bash
docker run --rm -p 127.0.0.1:8000:8000 \
  -v /absolute/path/to/your-compatible-model.pt:/app/models/visdrone_person_vehicle_pilot.pt:ro \
  -v aerovision-processed:/app/data/processed \
  aerovision:local
```

The image uses Python 3.12, installs CPU dependencies and FFmpeg, and runs the application as non-root UID/GID `10001`. Model weight files are excluded from the Docker build context and are never copied into the image; supply them through the read-only mount shown above. The application source remains readable; `/app/data/processed`, the virtual environment, and the runtime cache are writable by the application user. A supplied model must be readable by UID `10001` (normally mode `0644` for the file and searchable directories). The named output volume is writable with the image's directory ownership. For a bind-mounted output directory, grant UID/GID `10001` write permission on the host directory. The port binding exposes the service to the local computer only by default, not on all network interfaces.

## Performance Considerations

- The MVP performs inference synchronously on the API process.
- The YOLO model is loaded once and reused through FastAPI dependency caching.
- Video processing is frame-by-frame and does not save individual frames.
- Configurable upload, duration, frame, dimension, concurrency, request-rate, retention, and storage limits reduce resource exhaustion risk.
- Performance depends on CPU, dimensions, duration, and Ultralytics settings.
- Recorded timings are wall-clock measurements and are not real-time throughput guarantees.

## Limitations

- Image and video inference are synchronous.
- MP4 is the only supported video format.
- Real-time camera detection is not implemented.
- Multipart parsing can spool request bodies before the application-level chunked size check; place a request-body limit at the ingress or web server when exposing the service publicly.
- Concurrent large uploads may consume temporary disk and memory before inference admission.
- There is no authentication or authorization. In-memory rate and concurrency controls apply only to one application process.
- Docker execution requires Docker or a compatible runtime on the host.
- Licensing for application source, the custom model, training data, samples, and bundled dependencies has separate open questions. See [LICENSING_REVIEW.md](LICENSING_REVIEW.md); model redistribution rights are not established.

## Future Improvements

- Asynchronous job processing with polling or WebSockets
- Authentication and per-user workspaces
- Additional model formats and configurable class names
- Streaming progress and per-frame response events
- GPU capability as an optional deployment variant
- Object tracking and real-time camera inference
