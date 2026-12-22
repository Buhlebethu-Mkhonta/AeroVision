
from pydantic import BaseModel, Field


class Detection(BaseModel):
    """Represents one detected object."""

    class_id: int
    class_name: str
    confidence: float = Field(ge=0.0, le=1.0)
    bounding_box: tuple[float, float, float, float]


class DetectionResponse(BaseModel):
    """Represents the complete image detection response."""

    detections: list[Detection]
    total_detections: int = Field(ge=0)
    prediction_time_ms: float = Field(ge=0)
    annotated_image_url: str
