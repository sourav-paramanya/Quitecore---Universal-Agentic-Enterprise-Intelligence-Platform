"""Run the API: python -m app  (host/port from APP_HOST / APP_PORT)."""

import uvicorn

from app.core.config import get_settings
from app.core.logging import configure_logging

if __name__ == "__main__":
    s = get_settings()
    configure_logging(s.log_level)
    uvicorn.run("app.api.main:app", host=s.app_host, port=s.app_port, log_config=None)
