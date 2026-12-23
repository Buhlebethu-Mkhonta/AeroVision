import subprocess
from pathlib import Path

import cv2
import pytest

from aerovision.inference.video_processor import VideoProcessor

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_VIDEO = PROJECT_ROOT / "data" / "samples" / "test_video.mp4"


class FakeBoxes:
    def __len__(self):
        return 2


class FakeResult:
    boxes = FakeBoxes()

    def plot(self):
        import numpy as np

        return np.zeros((360, 640, 3), dtype=np.uint8)


class FakeModel:
    def predict(self, source, device, conf, verbose):
        return [FakeResult()]


class FakeDetector:
    # Keep the video pipeline test independent of model loading and inference cost.
    confidence = 0.25
    model = FakeModel()


def test_missing_video():
    processor = VideoProcessor(FakeDetector())
    with pytest.raises(FileNotFoundError):
        processor.process("data/samples/missing.mp4", "output.mp4")


def test_invalid_video(tmp_path):
    invalid = tmp_path / "invalid.mp4"
    invalid.write_bytes(b"not a video")
    processor = VideoProcessor(FakeDetector())

    with pytest.raises(ValueError, match="Could not open"):
        processor.process(invalid, tmp_path / "output.mp4")


def test_valid_video_processing(tmp_path):
    output = tmp_path / "annotated.mp4"
    processor = VideoProcessor(FakeDetector())

    result = processor.process(SAMPLE_VIDEO, output)

    assert output.is_file()
    assert result["total_frames"] == 3
    assert result["processed_frames"] == 3
    assert result["total_detections"] == 6
    assert result["fps"] == 1.0
    assert result["processing_time_ms"] >= 0

    capture = cv2.VideoCapture(str(output))
    assert capture.isOpened()
    assert int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) == 3
    capture.release()


def test_failed_conversion_removes_output_and_intermediate(tmp_path, monkeypatch):
    def fail_conversion(*args, **kwargs):
        raise subprocess.CalledProcessError(1, args[0], stderr="conversion failed")

    monkeypatch.setattr("aerovision.inference.video_processor.subprocess.run", fail_conversion)
    output = tmp_path / "annotated.mp4"
    processor = VideoProcessor(FakeDetector())

    with pytest.raises(RuntimeError, match="FFmpeg video conversion failed"):
        processor.process(SAMPLE_VIDEO, output)

    assert not output.exists()
    assert list(tmp_path.iterdir()) == []
