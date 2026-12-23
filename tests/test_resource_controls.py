import asyncio
import os
import threading
import time
from collections import deque

import pytest
from fastapi import HTTPException
from starlette.requests import Request

from aerovision.api import app as api_module


def test_cleanup_removes_only_expired_managed_outputs(tmp_path, monkeypatch):
    monkeypatch.setattr(api_module, "PROCESSED_DIR", tmp_path)
    now = time.time()
    expired = tmp_path / ("a" * 32 + ".jpg")
    recent = tmp_path / ("b" * 32 + ".mp4")
    active = tmp_path / ("c" * 32 + ".jpg")
    unrelated = tmp_path / "sample.jpg"
    for path in (expired, recent, active, unrelated):
        path.write_bytes(b"output")
    for path in (expired, active):
        os.utime(path, (now - 25 * 3600, now - 25 * 3600))

    api_module._active_outputs.add(active)
    try:
        assert api_module.cleanup_processed_files(now=now) == 1
    finally:
        api_module._active_outputs.discard(active)

    assert not expired.exists()
    assert recent.exists()
    assert active.exists()
    assert unrelated.exists()


def test_storage_reservation_rejects_job_without_deleting_recent_output(tmp_path, monkeypatch):
    monkeypatch.setattr(api_module, "PROCESSED_DIR", tmp_path)
    monkeypatch.setattr(api_module, "MAX_PROCESSED_STORAGE_BYTES", 8)
    recent = tmp_path / ("d" * 32 + ".jpg")
    recent.write_bytes(b"123456")
    candidate = tmp_path / ("e" * 32 + ".jpg")

    assert not api_module._reserve_output(candidate, 3)
    assert recent.read_bytes() == b"123456"
    assert candidate not in api_module._active_outputs


def test_completed_output_is_rejected_if_actual_size_exceeds_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(api_module, "PROCESSED_DIR", tmp_path)
    monkeypatch.setattr(api_module, "MAX_PROCESSED_STORAGE_BYTES", 8)
    existing = tmp_path / ("f" * 32 + ".jpg")
    existing.write_bytes(b"1234")
    candidate = tmp_path / ("1" * 32 + ".jpg")

    assert api_module._reserve_output(candidate, 2)
    candidate.write_bytes(b"12345")
    try:
        assert not api_module._output_fits_storage_limit(candidate)
    finally:
        candidate.unlink(missing_ok=True)
        api_module._release_output(candidate)


def test_image_capacity_is_nonblocking_and_released(monkeypatch):
    monkeypatch.setattr(api_module, "_image_slots", threading.BoundedSemaphore(1))
    first_job = api_module.acquire_image_slot()
    next(first_job)
    with pytest.raises(HTTPException) as error:
        next(api_module.acquire_image_slot())
    assert error.value.status_code == 503

    first_job.close()
    available_job = api_module.acquire_image_slot()
    next(available_job)
    available_job.close()


def test_rate_limit_uses_direct_peer_ip_and_returns_retry_after(monkeypatch):
    monkeypatch.setattr(api_module, "IMAGE_RATE_LIMIT", 2)
    monkeypatch.setattr(api_module, "RATE_LIMIT_WINDOW_SECONDS", 60)
    api_module._request_times.clear()
    request = Request(
        {
            "type": "http",
            "client": ("198.51.100.4", 1234),
            "headers": [(b"x-forwarded-for", b"203.0.113.8")],
        }
    )

    api_module.limit_image_requests(request)
    api_module.limit_image_requests(request)
    with pytest.raises(HTTPException) as error:
        api_module.limit_image_requests(request)

    assert error.value.status_code == 429
    assert "Retry-After" in error.value.headers
    assert ("198.51.100.4", "image") in api_module._request_times
    assert ("203.0.113.8", "image") not in api_module._request_times


def test_rate_limit_cleanup_removes_inactive_and_preserves_active_entries(monkeypatch):
    monkeypatch.setattr(api_module, "RATE_LIMIT_WINDOW_SECONDS", 60)
    inactive_queue = deque([30.0, 35.0])
    active_queue = deque([35.0, 99.0])
    api_module._request_times.clear()
    api_module._request_times[("198.51.100.9", "image")] = inactive_queue
    api_module._request_times[("198.51.100.10", "video")] = active_queue

    removed = api_module.cleanup_rate_limit_entries(now=100.0)

    assert removed == 1
    assert ("198.51.100.9", "image") not in api_module._request_times
    assert api_module._request_times[("198.51.100.10", "video")] is active_queue
    assert list(active_queue) == [35.0, 99.0]


def test_startup_error_explains_how_to_supply_model(tmp_path, monkeypatch):
    monkeypatch.setattr(api_module, "MODEL_PATH", tmp_path / "missing.pt")

    async def run_lifespan():
        async with api_module.lifespan(api_module.app):
            pass

    with pytest.raises(RuntimeError, match="AEROVISION_MODEL_PATH"):
        asyncio.run(run_lifespan())