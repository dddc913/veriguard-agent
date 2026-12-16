"""Shared pytest fixtures and lightweight server helpers for VeriGuard tests."""

from __future__ import annotations

import socket
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import httpx
import pytest
import uvicorn
from fastapi import FastAPI
from fastapi.testclient import TestClient

from veriguard.api.main import create_app
from veriguard.config import Settings

TEST_ADMIN_TOKEN = "test-admin-secret"


def make_offline_settings(tmp_path: Path, db_name: str = "test.db", **overrides: Any) -> Settings:
    """Create isolated offline Settings pointing at a temporary SQLite path."""
    params: dict[str, Any] = {
        "llm_provider": "offline_mock",
        "embedding_provider": "local_tfidf_hash",
        "rerank_provider": "local_lexical",
        "vector_backend": "local",
        "local_db_path": str(tmp_path / db_name),
        "admin_token": TEST_ADMIN_TOKEN,
    }
    params.update(overrides)
    return Settings(**params)


def free_port() -> int:
    """Reserve and return an available ephemeral localhost TCP port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@contextmanager
def run_local_asgi_server(
    app: Any,
    *,
    ready_path: str | None = "/openapi.json",
) -> Iterator[int]:
    """Run an ASGI app on a random localhost port in a background thread."""
    port = free_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    if ready_path:
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            try:
                resp = httpx.get(f"http://127.0.0.1:{port}{ready_path}", timeout=0.5)
                if resp.status_code < 500:
                    break
            except Exception:
                time.sleep(0.05)
    else:
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
                if probe.connect_ex(("127.0.0.1", port)) == 0:
                    break
            time.sleep(0.05)

    try:
        yield port
    finally:
        server.should_exit = True
        thread.join(timeout=3.0)


def issue_relay_key(
    client: TestClient,
    admin_headers: dict[str, str],
    **payload: Any,
) -> dict[str, Any]:
    """Issue a virtual relay key via the admin API and assert success."""
    body = {"label": "test-tenant", "profile": "strict", **payload}
    resp = client.post("/api/v1/relay/keys", headers=admin_headers, json=body)
    assert resp.status_code == 200, resp.text
    return resp.json()


@pytest.fixture
def admin_headers() -> dict[str, str]:
    return {"X-VeriGuard-Admin-Token": TEST_ADMIN_TOKEN}


@pytest.fixture
def offline_settings(tmp_path: Path) -> Settings:
    return make_offline_settings(tmp_path)


@pytest.fixture
def test_app(offline_settings: Settings) -> FastAPI:
    return create_app(settings=offline_settings)
