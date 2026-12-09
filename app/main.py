"""ASGI entry point: uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload"""

from app.core.config import get_settings
from app.core.logging import configure_logging

configure_logging(get_settings().log_level)

from app.api.main import app  # noqa: E402  (logging first, so import-time messages are JSON too)

__all__ = ["app"]
