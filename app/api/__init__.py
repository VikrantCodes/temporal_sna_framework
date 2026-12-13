"""API subpackage: FastAPI app + WebSocket server."""

from app.api.server import create_app

__all__ = ["create_app"]