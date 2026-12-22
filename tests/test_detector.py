from aerovision.inference.detector import ObjectDetector


def test_detector_initialisation():
    detector = ObjectDetector(
        model_path="models/visdrone_person_vehicle_pilot.pt",
        confidence=0.25,
    )

    assert detector.model is not None


def test_detector_image_detection():
    detector = ObjectDetector(
        model_path="models/visdrone_person_vehicle_pilot.pt",
        confidence=0.25,
    )

    results = detector.detect("data/samples/test_image.jpg")

    assert "detections" in results
    assert "total_detections" in results
    assert "prediction_time_ms" in results

    assert isinstance(results["detections"], list)
    assert results["total_detections"] >= 0
    assert results["prediction_time_ms"] > 0