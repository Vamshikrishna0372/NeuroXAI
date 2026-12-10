"""Lightweight thread-safe in-memory TTL cache for read-heavy NeuroXAI API routes."""

from __future__ import annotations

import threading
import time
from typing import Any, Callable, Dict, Optional, Tuple, TypeVar

T = TypeVar("T")


class TTLCache:
    """Thread-safe key-value store with per-entry expiration timestamps."""

    def __init__(self, default_ttl_seconds: float = 15.0, max_entries: int = 256) -> None:
        self.default_ttl_seconds = default_ttl_seconds
        self.max_entries = max_entries
        self._lock = threading.RLock()
        self._store: Dict[str, Tuple[float, Any]] = {}

    def get(self, key: str) -> Optional[Any]:
        now = time.monotonic()
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                return None
            expires_at, value = entry
            if now >= expires_at:
                self._store.pop(key, None)
                return None
            return value

    def set(self, key: str, value: Any, ttl_seconds: Optional[float] = None) -> None:
        ttl = self.default_ttl_seconds if ttl_seconds is None else float(ttl_seconds)
        expires_at = time.monotonic() + max(0.0, ttl)
        with self._lock:
            if len(self._store) >= self.max_entries and key not in self._store:
                self._prune_expired_locked(time.monotonic())
                if len(self._store) >= self.max_entries:
                    oldest_key = next(iter(self._store))
                    self._store.pop(oldest_key, None)
            self._store[key] = (expires_at, value)

    def get_or_set(
        self,
        key: str,
        loader: Callable[[], T],
        ttl_seconds: Optional[float] = None,
    ) -> T:
        cached = self.get(key)
        if cached is not None:
            return cached
        value = loader()
        self.set(key, value, ttl_seconds=ttl_seconds)
        return value

    def delete(self, key: str) -> bool:
        with self._lock:
            return self._store.pop(key, None) is not None

    def invalidate_prefix(self, prefix: str) -> int:
        with self._lock:
            keys = [k for k in self._store if k.startswith(prefix)]
            for key in keys:
                self._store.pop(key, None)
            return len(keys)

    def clear(self) -> None:
        with self._lock:
            self._store.clear()

    def size(self) -> int:
        with self._lock:
            self._prune_expired_locked(time.monotonic())
            return len(self._store)

    def _prune_expired_locked(self, now: float) -> None:
        expired = [k for k, (exp, _) in self._store.items() if now >= exp]
        for key in expired:
            self._store.pop(key, None)


# Shared route-level caches aligned with Phase 14 TTL targets
benchmarks_cache = TTLCache(default_ttl_seconds=60.0, max_entries=32)
admin_cache = TTLCache(default_ttl_seconds=15.0, max_entries=64)


def invalidate_admin_cache() -> None:
    """Clear cached admin overview and user governance payloads after state mutations."""
    admin_cache.clear()


def invalidate_benchmarks_cache() -> None:
    """Clear cached model benchmark payloads."""
    benchmarks_cache.clear()


def invalidate_all_caches() -> None:
    """Clear all runtime caches (useful in tests or artifact reloads)."""
    admin_cache.clear()
    benchmarks_cache.clear()
