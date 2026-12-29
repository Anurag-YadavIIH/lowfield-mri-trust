"""The web demo: uvicorn app.main:app

LFMRI_BUNDLE points to the folder with models and preset scans (default: app/bundle).
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path

import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse

from .service import Demo, UnknownChoice

HERE = Path(__file__).resolve().parent


def create_app(bundle: Path | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
        folder = bundle or Path(os.environ.get("LFMRI_BUNDLE", HERE / "bundle"))
        app.state.demo = Demo(folder)
        yield

    app = FastAPI(title="lowfield-mri-trust demo", lifespan=lifespan)

    @app.middleware("http")
    async def headers(request: Request, call_next):
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        return response

    @app.get("/", include_in_schema=False)
    def page():
        return FileResponse(HERE / "static" / "index.html")

    @app.get("/api/health")
    def health():
        return {"status": "ok"}

    @app.get("/api/options")
    def options():
        return app.state.demo.options()

    # A plain `def` runs in a worker thread, so the page stays responsive meanwhile.
    @app.get("/api/run")
    def run(case: str, method: str = "unrolled", acc: int = 4, size: int = 3, level: int = 1):
        """Reconstruct one preset slice, with a synthetic lesion unless size is 0."""
        try:
            return app.state.demo.run(case, method, acc, size, level)
        except UnknownChoice as error:
            raise HTTPException(422, str(error)) from error

    return app


app = create_app()
