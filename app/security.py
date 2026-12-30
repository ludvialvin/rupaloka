"""Keamanan: autentikasi token opsional dan pembatas laju per IP."""

from __future__ import annotations

import threading
import time
from collections import defaultdict, deque

from fastapi import Header, HTTPException, Request, status
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import JSONResponse

from app.config import settings

# Jalur yang selalu terbuka (halaman & aset statis agar UI bisa dimuat).
PUBLIC_PATHS = ("/", "/docs", "/redoc", "/openapi.json", "/favicon.ico", "/s/")
PUBLIC_PREFIXES = ("/static/", "/s/")


def _is_public(path: str) -> bool:
    if path in PUBLIC_PATHS or path == "/api/health":
        return True
    return any(path.startswith(prefix) for prefix in PUBLIC_PREFIXES)


async def require_token(
    request: Request,
    x_api_token: str | None = Header(default=None, alias="X-API-Token"),
    authorization: str | None = Header(default=None),
) -> None:
    """Dependency: validasi token bila `RUPALOKA_API_TOKEN` diisi."""
    if not settings.auth_enabled or _is_public(request.url.path):
        return
    provided = x_api_token or ""
    if not provided and authorization and authorization.lower().startswith("bearer "):
        provided = authorization[7:].strip()
    if provided != settings.api_token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token API tidak valid. Kirim header X-API-Token.",
            headers={"WWW-Authenticate": "Bearer"},
        )


class RateLimiter:
    """Pembatas laju sliding-window sederhana di memori (per kunci/IP)."""

    def __init__(self, per_minute: int, burst: int) -> None:
        self.per_minute = max(1, per_minute)
        self.capacity = max(1, burst)
        self._events: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def check(self, key: str) -> tuple[bool, float]:
        """Kembalikan (diizinkan, detik_tunggu)."""
        now = time.time()
        window = 60.0
        with self._lock:
            events = self._events[key]
            while events and now - events[0] > window:
                events.popleft()
            # Batas: kuota per menit, dengan lonjakan kecil sesaat.
            if len(events) >= self.per_minute:
                retry = max(1.0, window - (now - events[0]))
                return False, retry
            if len(events) >= self.capacity and len(events) >= self.per_minute:
                return False, max(1.0, window - (now - events[0]))
            events.append(now)
            if len(self._events) > 4096:  # cegah pertumbuhan tak terbatas
                for stale in [k for k, v in self._events.items() if not v][:1024]:
                    self._events.pop(stale, None)
            return True, 0.0

    def reset(self) -> None:
        with self._lock:
            self._events.clear()


rate_limiter = RateLimiter(settings.rate_limit_per_min, settings.rate_limit_burst)


class RateLimitMiddleware(BaseHTTPMiddleware):
    """Tolak permintaan API yang melebihi kuota per IP."""

    async def dispatch(self, request: Request, call_next):
        if settings.rate_limit_per_min > 0 and request.url.path.startswith("/api/"):
            client = request.client.host if request.client else "unknown"
            allowed, retry = rate_limiter.check(client)
            if not allowed:
                return JSONResponse(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    content={"detail": "Terlalu banyak permintaan. Coba lagi nanti."},
                    headers={"Retry-After": str(int(retry) + 1)},
                )
        return await call_next(request)


def safe_filename(name: str | None, fallback: str = "gambar") -> str:
    """Bersihkan nama file dari karakter berbahaya (cegah path traversal)."""
    if not name:
        return fallback
    candidate = name.replace("\\", "/").split("/")[-1].strip()
    cleaned = "".join(ch for ch in candidate if ch.isalnum() or ch in "._- ()")
    cleaned = cleaned.strip(". ")
    if not cleaned:
        return fallback
    return cleaned[:120]
