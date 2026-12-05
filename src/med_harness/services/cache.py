from __future__ import annotations

import threading
import time
from collections import OrderedDict
from typing import Any, Optional


class LocalResultCache:
    """线程安全的本地 LRU 缓存，支持 TTL 过期与重复工具/切片查询加速。"""

    def __init__(self, max_items: int = 256, ttl_seconds: float = 1800.0) -> None:
        self.max_items = max(1, int(max_items))
        self.ttl_seconds = float(ttl_seconds)
        self._lock = threading.Lock()
        self._store: OrderedDict[str, tuple[float, Any]] = OrderedDict()
        self.hits = 0
        self.misses = 0

    def get(self, key: str) -> Optional[Any]:
        now = time.time()
        with self._lock:
            item = self._store.get(key)
            if item is None:
                self.misses += 1
                return None
            ts, val = item
            if self.ttl_seconds > 0 and (now - ts) > self.ttl_seconds:
                self._store.pop(key, None)
                self.misses += 1
                return None
            self._store.move_to_end(key)
            self.hits += 1
            return val

    def set(self, key: str, value: Any) -> None:
        now = time.time()
        with self._lock:
            self._store[key] = (now, value)
            self._store.move_to_end(key)
            while len(self._store) > self.max_items:
                self._store.popitem(last=False)

    def clear(self) -> int:
        with self._lock:
            n = len(self._store)
            self._store.clear()
            return n

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "size": len(self._store),
                "max_items": self.max_items,
                "hits": self.hits,
                "misses": self.misses,
            }
