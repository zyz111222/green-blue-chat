#!/usr/bin/env python3
"""Multi-worker async reverse proxy with global least-inflight balancing across workers."""
import fcntl
import mmap
import os
import struct
import httpx
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse

BACKENDS = [b.strip() for b in os.environ.get("PROXY_BACKENDS", "").split(",") if b.strip()]
if not BACKENDS:
    raise RuntimeError("PROXY_BACKENDS env var must be set (comma-separated URLs)")
N = len(BACKENDS)
STATE_PATH = os.environ.get("PROXY_STATE_FILE", "/dev/shm/multi_proxy_state.bin")
LOCK_PATH = STATE_PATH + ".lock"
STATE_SIZE = (N + 1) * 8

app = FastAPI()
_client: httpx.AsyncClient | None = None
_mm: mmap.mmap | None = None
_state_fd: int | None = None
_lock_fd: int | None = None


def _ensure_state():
    global _mm, _state_fd, _lock_fd
    if _mm is not None:
        return
    _lock_fd = os.open(LOCK_PATH, os.O_CREAT | os.O_RDWR, 0o666)
    fcntl.flock(_lock_fd, fcntl.LOCK_EX)
    try:
        _state_fd = os.open(STATE_PATH, os.O_CREAT | os.O_RDWR, 0o666)
        st = os.fstat(_state_fd)
        if st.st_size < STATE_SIZE:
            os.ftruncate(_state_fd, STATE_SIZE)
        _mm = mmap.mmap(_state_fd, STATE_SIZE)
    finally:
        fcntl.flock(_lock_fd, fcntl.LOCK_UN)


def _acquire_backend() -> int:
    assert _mm is not None and _lock_fd is not None
    fcntl.flock(_lock_fd, fcntl.LOCK_EX)
    try:
        vals = list(struct.unpack(f"<{N + 1}q", _mm[:STATE_SIZE]))
        inflight = vals[:N]
        cursor = vals[N] % N
        best = cursor
        best_val = inflight[cursor]
        for off in range(1, N):
            i = (cursor + off) % N
            if inflight[i] < best_val:
                best = i
                best_val = inflight[i]
        inflight[best] += 1
        vals[:N] = inflight
        vals[N] = (best + 1) % N
        _mm[:STATE_SIZE] = struct.pack(f"<{N + 1}q", *vals)
        return best
    finally:
        fcntl.flock(_lock_fd, fcntl.LOCK_UN)


def _release_backend(idx: int):
    assert _mm is not None and _lock_fd is not None
    fcntl.flock(_lock_fd, fcntl.LOCK_EX)
    try:
        vals = list(struct.unpack(f"<{N + 1}q", _mm[:STATE_SIZE]))
        if vals[idx] > 0:
            vals[idx] -= 1
        _mm[:STATE_SIZE] = struct.pack(f"<{N + 1}q", *vals)
    finally:
        fcntl.flock(_lock_fd, fcntl.LOCK_UN)


@app.on_event("startup")
async def _startup():
    global _client
    _ensure_state()
    limits = httpx.Limits(max_connections=2000, max_keepalive_connections=0)
    timeout = httpx.Timeout(connect=30.0, read=1800.0, write=1800.0, pool=60.0)
    _client = httpx.AsyncClient(limits=limits, timeout=timeout)


@app.on_event("shutdown")
async def _shutdown():
    if _client is not None:
        await _client.aclose()
    if _mm is not None:
        _mm.close()
    if _state_fd is not None:
        os.close(_state_fd)
    if _lock_fd is not None:
        os.close(_lock_fd)


@app.get("/health")
async def health():
    _ensure_state()
    vals = list(struct.unpack(f"<{N + 1}q", _mm[:STATE_SIZE]))
    return {"status": "ok", "backends": N, "inflight": vals[:N]}


@app.api_route("/{path:path}", methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"])
async def proxy(path: str, request: Request):
    assert _client is not None
    idx = _acquire_backend()
    backend = BACKENDS[idx]
    url = f"{backend}/{path}"
    if request.url.query:
        url = f"{url}?{request.url.query}"

    try:
        body = await request.body()
        headers = {
            k: v for k, v in request.headers.items()
            if k.lower() not in ("host", "content-length", "connection", "transfer-encoding")
        }
        req = _client.build_request(request.method, url, content=body, headers=headers)
        resp = await _client.send(req, stream=True)
    except Exception:
        _release_backend(idx)
        raise

    resp_headers = {
        k: v for k, v in resp.headers.items()
        if k.lower() not in ("content-length", "transfer-encoding", "connection", "content-encoding")
    }

    async def _iter():
        try:
            async for chunk in resp.aiter_raw():
                if chunk:
                    yield chunk
        finally:
            await resp.aclose()
            _release_backend(idx)

    return StreamingResponse(
        _iter(),
        status_code=resp.status_code,
        headers=resp_headers,
        media_type=resp.headers.get("content-type"),
    )
