from pydantic import BaseModel, Field


class Detection(BaseModel):
    """One detected object; bounding_box is [x1, y1, x2, y2] in pixels."""

    class_id: int = Field(ge=0)
    class_name: str = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)
    bounding_box: tuple[float, float, float, float]


class DetectionResponse(BaseModel):
    """Represents a complete image detection response."""

    detections: list[Detection]
    total_detections: int = Field(ge=0)
    prediction_time_ms: float = Field(ge=0)
    annotated_image_url: str = Field(min_length=1)


class VideoDetectionResponse(BaseModel):
    """Represents a complete video detection response."""

    total_frames: int = Field(ge=0)
    processed_frames: int = Field(ge=0)
    total_detections: int = Field(ge=0)
    fps: float = Field(gt=0)
    processing_time_ms: float = Field(ge=0)
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    annotated_video_url: str = Field(min_length=1)
