
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from aerovision.api.app import app, get_detector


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

   

@pytest.fixture
def client():
    app.dependency_overrides[get_detector] = lambda: MockDetector()

    with TestClient(app) as test_client:
        yield test_client

    app.dependency_overrides.clear()


def test_health_endpoint(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_successful_image_detection(client):
    image_path = (
        Path(__file__).resolve().parents[1]
        / "data"
        / "samples"
        / "test_image.jpg"
    )

    with image_path.open("rb") as image:
        response = client.post(
            "/detect",
            files={"file": ("test_image.jpg", image, "image/jpeg")},
        )

    assert response.status_code == 200

    data = response.json()

    assert data["total_detections"] == 1
    assert data["detections"][0]["class_name"] == "vehicle"
    assert data["prediction_time_ms"] == 25.5

    assert "annotated_image_url" in data

    image_response = client.get(data["annotated_image_url"])

    assert image_response.status_code == 200
    assert image_response.content == b"test image output"


def test_unsupported_file_format(client):
    response = client.post(
        "/detect",
        files={"file": ("document.txt", b"test content", "text/plain")},
    )

    assert response.status_code == 400


def test_invalid_image_content(client):
    response = client.post(
        "/detect",
        files={"file": ("invalid.jpg", b"not an image", "image/jpeg")},
    )

    assert response.status_code == 400


def test_oversized_image(client):
    oversized_content = b"x" * (10 * 1024 * 1024 + 1)

    response = client.post(
        "/detect",
        files={"file": ("large.jpg", oversized_content, "image/jpeg")},
    )

    assert response.status_code == 413
