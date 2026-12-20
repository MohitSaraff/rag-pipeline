from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass


@dataclass
class RateLimitDecision:
    allowed: bool
    limit: int
    remaining: int
    retry_after_seconds: int = 0


class SlidingWindowRateLimiter:
    """In-memory per-client sliding-window rate limiter with idle bucket eviction."""

    def __init__(
        self,
        max_requests: int = 60,
        window_seconds: int = 60,
        max_clients: int = 10_000,
    ) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self.max_clients = max_clients
        self._buckets: dict[str, deque[float]] = {}
        self._last_sweep: float = 0.0

    def _evict_expired(self, cutoff: float) -> None:
        stale = [key for key, q in self._buckets.items() if not q or q[-1] <= cutoff]
        for key in stale:
            self._buckets.pop(key, None)

    def check(self, client_key: str, now: float | None = None) -> RateLimitDecision:
        ts = now if now is not None else time.monotonic()
        cutoff = ts - self.window_seconds

        if ts - self._last_sweep >= self.window_seconds or len(self._buckets) > self.max_clients:
            self._evict_expired(cutoff)
            self._last_sweep = ts

        bucket = self._buckets.get(client_key)
        if bucket is None:
            bucket = deque()
            self._buckets[client_key] = bucket

        while bucket and bucket[0] <= cutoff:
            bucket.popleft()

        if len(bucket) >= self.max_requests:
            retry_after = max(1, math.ceil(self.window_seconds - (ts - bucket[0])))
            return RateLimitDecision(
                allowed=False,
                limit=self.max_requests,
                remaining=0,
                retry_after_seconds=retry_after,
            )

        bucket.append(ts)
        return RateLimitDecision(
            allowed=True,
            limit=self.max_requests,
            remaining=max(0, self.max_requests - len(bucket)),
            retry_after_seconds=0,
        )

    def reset(self) -> None:
        self._buckets.clear()
