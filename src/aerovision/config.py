import os


def _positive_int(name: str, default: int) -> int:
    raw_value = os.getenv(name)
    if raw_value is None:
        return default
    try:
        value = int(raw_value)
    except ValueError as exc:
        raise RuntimeError(f"{name} must be a positive integer.") from exc
    if value < 1:
        raise RuntimeError(f"{name} must be a positive integer.")
    return value


MAX_IMAGE_SIZE_BYTES = _positive_int("AEROVISION_MAX_IMAGE_SIZE_MB", 10) * 1024 * 1024
MAX_VIDEO_SIZE_BYTES = _positive_int("AEROVISION_MAX_VIDEO_SIZE_MB", 100) * 1024 * 1024
MAX_VIDEO_DURATION_SECONDS = _positive_int("AEROVISION_MAX_VIDEO_DURATION_SECONDS", 60)
MAX_VIDEO_FRAMES = _positive_int("AEROVISION_MAX_VIDEO_FRAMES", 1_800)
MAX_VIDEO_DIMENSION = _positive_int("AEROVISION_MAX_VIDEO_DIMENSION", 1_920)
PROCESSED_RETENTION_HOURS = _positive_int("AEROVISION_PROCESSED_RETENTION_HOURS", 24)
MAX_PROCESSED_STORAGE_BYTES = (
    _positive_int("AEROVISION_MAX_PROCESSED_STORAGE_MB", 1_024) * 1024 * 1024
)
MAX_CONCURRENT_IMAGE_JOBS = _positive_int("AEROVISION_MAX_CONCURRENT_IMAGE_JOBS", 2)
MAX_CONCURRENT_VIDEO_JOBS = _positive_int("AEROVISION_MAX_CONCURRENT_VIDEO_JOBS", 1)
IMAGE_RATE_LIMIT = _positive_int("AEROVISION_IMAGE_RATE_LIMIT", 10)
VIDEO_RATE_LIMIT = _positive_int("AEROVISION_VIDEO_RATE_LIMIT", 3)
RATE_LIMIT_WINDOW_SECONDS = _positive_int("AEROVISION_RATE_LIMIT_WINDOW_SECONDS", 60)
CLEANUP_INTERVAL_SECONDS = _positive_int("AEROVISION_CLEANUP_INTERVAL_SECONDS", 3_600)