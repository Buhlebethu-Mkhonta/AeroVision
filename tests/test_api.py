from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from aerovision.api import app as api_module
from aerovision.api.app import app, get_detector, get_video_processor


class MockDetector:
    """Lightweight detector for API tests."""

    def detect(self, image_path, output_path=None):
        if output_path is not None:
            Path(output_path).write_bytes(b"test image output")

        return {
            "detections": [
                {
                    "class_id": 1,
                    "class_name": "vehicle",
                    "confidence": 0.93,
                    "bounding_box": [100.0, 200.0, 300.0, 400.0],
                }
            ],
            "total_detections": 1,
            "prediction_time_ms": 25.5,
        }


class MockVideoProcessor:
    def process(self, video_path, output_path):
        Path(output_path).write_bytes(b"test video output")
        return {
            "total_frames": 3,
            "processed_frames": 3,
            "total_detections": 6,
            "fps": 1.0,
            "processing_time_ms": 125.5,
            "output_path": str(output_path),
        }


@pytest.fixture
def client():
    # Replace heavyweight inference with deterministic outputs for API behavior tests.
    api_module._request_times.clear()
    app.dependency_overrides[get_detector] = lambda: MockDetector()
    app.dependency_overrides[get_video_processor] = lambda: MockVideoProcessor()

    with TestClient(app) as test_client:
        yield test_client

    app.dependency_overrides.clear()


def test_health_endpoint(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_web_interface(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "AeroVision" in response.text


def test_successful_image_detection(client):
    image_path = Path(__file__).resolve().parents[1] / "data" / "samples" / "test_image.jpg"
    with image_path.open("rb") as image:
        response = client.post("/detect", files={"file": ("test_image.jpg", image, "image/jpeg")})

    assert response.status_code == 200
    data = response.json()
    assert data["total_detections"] == 1
    assert data["detections"][0]["class_name"] == "vehicle"
    assert data["prediction_time_ms"] == 25.5

    image_response = client.get(data["annotated_image_url"])
    assert image_response.status_code == 200
    assert image_response.content == b"test image output"


def test_unsupported_image_format(client):
    response = client.post("/detect", files={"file": ("document.txt", b"test", "text/plain")})
    assert response.status_code == 400


def test_invalid_image_content(client):
    response = client.post("/detect", files={"file": ("invalid.jpg", b"not an image", "image/jpeg")})
    assert response.status_code == 400


def test_inference_failure_hides_details_and_removes_partial_output(client, tmp_path, monkeypatch):
    image_path = Path(__file__).resolve().parents[1] / "data" / "samples" / "test_image.jpg"
    monkeypatch.setattr(api_module, "PROCESSED_DIR", tmp_path)

    class FailingDetector:
        def detect(self, image_path, output_path=None):
            Path(output_path).write_bytes(b"partial result")
            raise RuntimeError("private path /srv/aerovision/weights/model.pt")

    app.dependency_overrides[get_detector] = lambda: FailingDetector()
    original_save_upload = api_module.save_upload
    temporary_files = []

    def track_upload(*args, **kwargs):
        temporary_file, size = original_save_upload(*args, **kwargs)
        temporary_files.append(temporary_file)
        return temporary_file, size

    monkeypatch.setattr(api_module, "save_upload", track_upload)
    with image_path.open("rb") as image:
        response = client.post("/detect", files={"file": ("test_image.jpg", image, "image/jpeg")})

    assert response.status_code == 500
    assert "private path" not in response.text
    assert list(tmp_path.iterdir()) == []
    assert temporary_files and temporary_files[0].closed


def test_oversized_image(client):
    response = client.post("/detect", files={"file": ("large.jpg", b"x" * (10 * 1024 * 1024 + 1), "image/jpeg")})
    assert response.status_code == 413


def test_successful_video_detection(client):
    video_path = Path(__file__).resolve().parents[1] / "data" / "samples" / "test_video.mp4"
    with video_path.open("rb") as video:
        response = client.post("/detect/video", files={"file": ("test_video.mp4", video, "video/mp4")})

    assert response.status_code == 200
    data = response.json()
    assert data["total_frames"] == 3
    assert data["processed_frames"] == 3
    assert data["total_detections"] == 6
    assert data["fps"] == 1.0
    assert data["width"] == 640
    assert data["height"] == 360

    video_response = client.get(data["annotated_video_url"])
    assert video_response.status_code == 200
    assert video_response.content == b"test video output"


def test_unsupported_video_format(client):
    response = client.post("/detect/video", files={"file": ("video.mov", b"test", "video/quicktime")})
    assert response.status_code == 400


def test_invalid_video_content(client):
    response = client.post("/detect/video", files={"file": ("invalid.mp4", b"not a video", "video/mp4")})
    assert response.status_code == 400


def test_oversized_video(client):
    response = client.post("/detect/video", files={"file": ("large.mp4", b"x" * (100 * 1024 * 1024 + 1), "video/mp4")})
    assert response.status_code == 413
