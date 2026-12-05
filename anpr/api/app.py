"""FastAPI application factory."""
from __future__ import annotations

import asyncio
import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from ..config import Settings, load_settings
from . import routes_cameras, routes_data
from .state import AppState

log = logging.getLogger(__name__)
WEB_DIR = Path(__file__).resolve().parent.parent / "web" / "static"


def create_app(settings: Settings | None = None, models=None, preload_models: bool = False) -> FastAPI:
    settings = settings or load_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        st: AppState = app.state.anpr
        st.broadcaster.bind(asyncio.get_running_loop())
        st.start(preload_models)
        yield
        await asyncio.to_thread(st.shutdown)

    app = FastAPI(title="Mini ANPR Traffic Monitor", version="1.0.0", lifespan=lifespan)
    app.state.anpr = AppState(settings, models)
    app.include_router(routes_cameras.router)
    app.include_router(routes_data.router)
    app.mount("/images", StaticFiles(directory=str(settings.images_dir)), name="images")
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(WEB_DIR / "index.html")

    @app.get("/api/health")
    def health(request: Request):
        st: AppState = request.app.state.anpr
        return {"ok": True, "models": st.models.status(), "cameras": st.cameras.status()}

    @app.websocket("/ws")
    async def ws(websocket: WebSocket):
        st: AppState = websocket.app.state.anpr
        await websocket.accept()
        q = st.broadcaster.subscribe()
        try:
            await websocket.send_text(json.dumps({"type": "hello", "cameras": st.cameras.status(),
                                                  "recent": st.broadcaster.recent[-20:]}, default=str))
            while True:
                try:
                    msg = await asyncio.wait_for(q.get(), timeout=15)
                    await websocket.send_text(msg)
                except asyncio.TimeoutError:
                    await websocket.send_text(json.dumps({"type": "ping"}))
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            st.broadcaster.unsubscribe(q)

    return app
