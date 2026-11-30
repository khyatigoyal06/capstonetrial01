"""Vercel ASGI entrypoint for the FastAPI application."""

import os

if os.getenv("VERCEL"):
    if not os.getenv("DEMO_AUTH_USERNAME") or not os.getenv("DEMO_AUTH_PASSWORD"):
        raise RuntimeError("Set DEMO_AUTH_USERNAME and DEMO_AUTH_PASSWORD in Vercel before deploying.")
    os.environ.setdefault("ANALYSIS_DB_PATH", "/tmp/analyses.sqlite3")
    os.environ.setdefault("METRICS_PORT", "0")
    os.environ.setdefault("HF_HOME", "/tmp/huggingface")
    os.environ.setdefault("TORCH_HOME", "/tmp/torch")
    os.environ.setdefault("HOME", "/tmp")

from api.main import app

__all__ = ["app"]
