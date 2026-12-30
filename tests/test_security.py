"""Tes keamanan: safe_filename, RateLimiter, dan dependency require_token."""

from __future__ import annotations

import asyncio

import pytest
from fastapi import HTTPException
from starlette.requests import Request

from app import security
from app.config import Settings
from app.security import RateLimiter, require_token, safe_filename

# --------------------------------------------------------------------------
# safe_filename
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name,expected",
    [
        ("../../etc/passwd", "passwd"),
        ("..\\..\\windows\\system32\\evil.dll", "evil.dll"),
        ("/var/www/foto.png", "foto.png"),
        ("..", "gambar"),
        (".", "gambar"),
        ("", "gambar"),
        (None, "gambar"),
        ("   ", "gambar"),
        ("normal name.png", "normal name.png"),
        ("foto (1).png", "foto (1).png"),
        ("../../", "gambar"),
    ],
)
def test_safe_filename_strips_traversal(name, expected) -> None:
    assert safe_filename(name) == expected


def test_safe_filename_never_contains_separators() -> None:
    cleaned = safe_filename("../../../etc/passwd")
    assert "/" not in cleaned and "\\" not in cleaned and ".." not in cleaned


def test_safe_filename_uses_custom_fallback() -> None:
    assert safe_filename(None, fallback="berkas") == "berkas"


def test_safe_filename_truncates_long_names() -> None:
    assert len(safe_filename("a" * 500 + ".png")) == 120


def test_safe_filename_removes_control_characters() -> None:
    assert safe_filename("na\x00ma\x01buruk.png") == "namaburuk.png"


# --------------------------------------------------------------------------
# RateLimiter
# --------------------------------------------------------------------------


def test_rate_limiter_allows_within_limit() -> None:
    limiter = RateLimiter(per_minute=3, burst=3)
    for _ in range(3):
        allowed, retry = limiter.check("1.2.3.4")
        assert allowed is True
        assert retry == 0.0


def test_rate_limiter_blocks_after_limit() -> None:
    limiter = RateLimiter(per_minute=2, burst=2)
    assert limiter.check("ip")[0] is True
    assert limiter.check("ip")[0] is True
    allowed, retry = limiter.check("ip")
    assert allowed is False
    assert retry > 0
    assert retry <= 60.0


def test_rate_limiter_keys_are_independent() -> None:
    limiter = RateLimiter(per_minute=1, burst=1)
    assert limiter.check("a")[0] is True
    assert limiter.check("b")[0] is True
    assert limiter.check("a")[0] is False
    assert limiter.check("b")[0] is False


def test_rate_limiter_reset_clears_state() -> None:
    limiter = RateLimiter(per_minute=1, burst=1)
    assert limiter.check("ip")[0] is True
    assert limiter.check("ip")[0] is False
    limiter.reset()
    assert limiter.check("ip")[0] is True


def test_rate_limiter_enforces_minimum_quota() -> None:
    limiter = RateLimiter(per_minute=0, burst=0)
    assert limiter.per_minute == 1
    assert limiter.capacity == 1


def test_rate_limiter_window_expiry(monkeypatch) -> None:
    """Setelah jendela 60 detik lewat, kuota pulih."""
    limiter = RateLimiter(per_minute=1, burst=1)
    fake_now = [1000.0]
    monkeypatch.setattr(security.time, "time", lambda: fake_now[0])
    assert limiter.check("ip")[0] is True
    assert limiter.check("ip")[0] is False
    fake_now[0] += 61.0
    assert limiter.check("ip")[0] is True


# --------------------------------------------------------------------------
# require_token
# --------------------------------------------------------------------------


def make_request(path: str = "/api/enhance", headers: dict[str, str] | None = None) -> Request:
    """Bangun starlette.Request minimal dengan scope ASGI."""
    raw_headers = [
        (key.lower().encode("latin-1"), value.encode("latin-1")) for key, value in (headers or {}).items()
    ]
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("latin-1"),
        "query_string": b"",
        "root_path": "",
        "headers": raw_headers,
        "client": ("127.0.0.1", 12345),
        "server": ("testserver", 80),
    }
    return Request(scope)


def test_auth_disabled_by_default() -> None:
    assert Settings().auth_enabled is False
    assert Settings(api_token="").auth_enabled is False
    assert Settings(api_token="rahasia").auth_enabled is True


def test_api_token_from_env_is_stripped(monkeypatch) -> None:
    """load_settings() membuang spasi; token kosong berarti auth nonaktif."""
    from app.config import load_settings

    monkeypatch.setenv("RUPALOKA_API_TOKEN", "   ")
    assert load_settings().auth_enabled is False
    monkeypatch.setenv("RUPALOKA_API_TOKEN", "  rahasia  ")
    loaded = load_settings()
    assert loaded.api_token == "rahasia"
    assert loaded.auth_enabled is True


def test_require_token_noop_when_auth_disabled(monkeypatch) -> None:
    monkeypatch.setattr(security, "settings", Settings())
    asyncio.run(require_token(make_request(), x_api_token=None, authorization=None))


def test_require_token_accepts_correct_header(monkeypatch) -> None:
    monkeypatch.setattr(security, "settings", Settings(api_token="secret"))
    asyncio.run(require_token(make_request(), x_api_token="secret", authorization=None))


def test_require_token_accepts_bearer_authorization(monkeypatch) -> None:
    monkeypatch.setattr(security, "settings", Settings(api_token="secret"))
    asyncio.run(require_token(make_request(), x_api_token=None, authorization="Bearer secret"))


def test_require_token_rejects_wrong_token(monkeypatch) -> None:
    monkeypatch.setattr(security, "settings", Settings(api_token="secret"))
    with pytest.raises(HTTPException) as exc_info:
        asyncio.run(require_token(make_request(), x_api_token="salah", authorization=None))
    assert exc_info.value.status_code == 401
    assert exc_info.value.headers["WWW-Authenticate"] == "Bearer"


def test_require_token_rejects_missing_token(monkeypatch) -> None:
    monkeypatch.setattr(security, "settings", Settings(api_token="secret"))
    with pytest.raises(HTTPException) as exc_info:
        asyncio.run(require_token(make_request(), x_api_token=None, authorization=None))
    assert exc_info.value.status_code == 401


def test_require_token_allows_public_paths(monkeypatch) -> None:
    monkeypatch.setattr(security, "settings", Settings(api_token="secret"))
    for path in ("/", "/api/health", "/docs", "/openapi.json", "/static/app.js", "/s/abc"):
        asyncio.run(require_token(make_request(path), x_api_token=None, authorization=None))


def test_require_token_protects_api_path(monkeypatch) -> None:
    monkeypatch.setattr(security, "settings", Settings(api_token="secret"))
    with pytest.raises(HTTPException):
        asyncio.run(require_token(make_request("/api/upscale"), x_api_token=None, authorization=None))


def test_is_public_helper() -> None:
    is_public = security._is_public
    assert is_public("/") is True
    assert is_public("/api/health") is True
    assert is_public("/static/css/app.css") is True
    assert is_public("/s/abc") is True
    assert is_public("/api/store") is False
    assert is_public("/api/upscale") is False


def test_public_paths_constant_contains_ui_entries() -> None:
    assert "/" in security.PUBLIC_PATHS
    assert "/docs" in security.PUBLIC_PATHS
    # /api/health terbuka lewat _is_public, bukan daftar PUBLIC_PATHS.
    assert security._is_public("/api/health") is True
    assert "/s/" in security.PUBLIC_PREFIXES
    assert "/static/" in security.PUBLIC_PREFIXES
