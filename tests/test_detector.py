from pathlib import Path

import pytest

from aerovision.inference.detector import ObjectDetector

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "visdrone_person_vehicle_pilot.pt"
SAMPLE_IMAGE = PROJECT_ROOT / "data" / "samples" / "test_image.jpg"


@pytest.mark.skipif(not MODEL_PATH.is_file(), reason="Supply a compatible model to run model integration tests.")
def test_detector_initialisation():
    detector = ObjectDetector(model_path=MODEL_PATH, confidence=0.25)
    assert detector.model is not None


def test_missing_model():
    with pytest.raises(FileNotFoundError):
        ObjectDetector(model_path="models/does-not-exist.pt")


@pytest.mark.skipif(not MODEL_PATH.is_file(), reason="Supply a compatible model to run model integration tests.")
def test_missing_image():
    detector = ObjectDetector(model_path=MODEL_PATH)
    with pytest.raises(FileNotFoundError):
        detector.detect("data/samples/does-not-exist.jpg")


def test_invalid_confidence():
    with pytest.raises(ValueError):
        ObjectDetector(model_path=MODEL_PATH, confidence=1.5)


@pytest.mark.skipif(not MODEL_PATH.is_file(), reason="Supply a compatible model to run model integration tests.")
def test_detector_image_detection(tmp_path):
    # This integration test uses the separately supplied model and sample image.
    detector = ObjectDetector(model_path=MODEL_PATH, confidence=0.25)
    output_path = tmp_path / "annotated.jpg"
    results = detector.detect(SAMPLE_IMAGE, output_path=output_path)

    assert isinstance(results["detections"], list)
    assert results["total_detections"] == len(results["detections"])
    assert results["prediction_time_ms"] > 0
    assert output_path.is_file()

    for item in results["detections"]:
        assert item["class_id"] in (0, 1)
        assert item["class_name"] in ("person", "vehicle")
        assert 0 <= item["confidence"] <= 1
        assert len(item["bounding_box"]) == 4