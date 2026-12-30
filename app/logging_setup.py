"""Logging terstruktur (JSON) dan metrik sederhana untuk inferensi & permintaan."""

from __future__ import annotations

import json
import logging
import sys
import threading
import time
from collections import defaultdict
from statistics import mean
from typing import Any

_lock = threading.Lock()
_counters: dict[str, int] = defaultdict(int)
_durations: dict[str, list[float]] = defaultdict(list)
_started_at = time.time()

_MAX_SAMPLES = 500


class JsonFormatter(logging.Formatter):
    """Format log satu baris JSON agar mudah diurai mesin."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(record.created)),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for key, value in getattr(record, "extra_fields", {}).items():
            payload[key] = value
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


class TextFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        base = f"{self.formatTime(record, '%H:%M:%S')} {record.levelname:<7} {record.name}: {record.getMessage()}"
        extra = getattr(record, "extra_fields", None)
        if extra:
            base += " " + " ".join(f"{k}={v}" for k, v in extra.items())
        if record.exc_info:
            base += "\n" + self.formatException(record.exc_info)
        return base


def setup_logging(level: str = "INFO", json_output: bool = True) -> None:
    """Pasang handler root logger sekali saja."""
    root = logging.getLogger()
    if getattr(root, "_rupaloka_configured", False):
        return
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter() if json_output else TextFormatter())
    root.handlers = [handler]
    root.setLevel(getattr(logging, level.upper(), logging.INFO))
    root._rupaloka_configured = True  # type: ignore[attr-defined]


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)


def log_event(logger: logging.Logger, message: str, **fields: Any) -> None:
    """Catat log dengan field tambahan terstruktur."""
    logger.info(message, extra={"extra_fields": fields})


def _observe(key: str, duration: float) -> None:
    samples = _durations[key]
    samples.append(duration)
    if len(samples) > _MAX_SAMPLES:
        del samples[0]


def record_request(path: str, method: str, status: int, duration: float) -> None:
    with _lock:
        _counters["http.requests"] += 1
        _counters[f"http.status.{status // 100}xx"] += 1
        _counters[f"http.route.{method} {path}"] += 1
        _observe("http.duration", duration)


def record_inference(name: str, duration: float, ok: bool = True, scale: int | None = None) -> None:
    with _lock:
        _counters[f"inference.{name}.total"] += 1
        _counters[f"inference.{name}.{'ok' if ok else 'error'}"] += 1
        if scale:
            _counters[f"inference.{name}.scale{scale}"] += 1
        _observe(f"inference.{name}.duration", duration)


def metrics_snapshot() -> dict[str, Any]:
    """Ringkasan metrik untuk endpoint /api/metrics."""
    with _lock:
        durations = {
            key.replace(".", "_") + "_ms": {
                "count": len(values),
                "avg": round(mean(values) * 1000, 2),
                "max": round(max(values) * 1000, 2),
            }
            for key, values in _durations.items()
            if values
        }
        counters = dict(_counters)
    return {
        "uptime_seconds": round(time.time() - _started_at, 1),
        "counters": counters,
        "latency": durations,
    }
