import hashlib
import json
import time

import redis

CACHE_TTL_SECONDS = 24 * 60 * 60
MEMORY_CACHE_MAX_ITEMS = 500


class ResponseCache:
    """Caches answers by prompt for 24 hours.

    Uses Redis when it is reachable. When it is not (for example on a free host
    with no Redis server), it falls back to an in-process dictionary with the same
    TTL, so repeated prompts are still served for $0 on a single instance.
    """

    def __init__(self, url: str):
        self.client = redis.Redis.from_url(url, decode_responses=True, socket_timeout=1)
        self._memory: dict[str, tuple[float, str]] = {}
        try:
            self.client.ping()
            self.backend = "redis"
        except redis.RedisError:
            self.client = None
            self.backend = "memory"

    @staticmethod
    def make_key(prompt: str) -> str:
        digest = hashlib.sha256(prompt.strip().encode("utf-8")).hexdigest()
        return f"llm-cache:{digest}"

    def get(self, prompt: str) -> dict | None:
        key = self.make_key(prompt)
        if self.client is not None:
            try:
                value = self.client.get(key)
                return json.loads(value) if value else None
            except redis.RedisError:
                pass  # Redis went away: fall through to the memory cache
        entry = self._memory.get(key)
        if entry is None:
            return None
        expires_at, value = entry
        if time.time() > expires_at:
            self._memory.pop(key, None)
            return None
        return json.loads(value)

    def set(self, prompt: str, data: dict) -> None:
        key = self.make_key(prompt)
        value = json.dumps(data)
        if self.client is not None:
            try:
                self.client.set(key, value, ex=CACHE_TTL_SECONDS)
                return
            except redis.RedisError:
                pass
        if len(self._memory) >= MEMORY_CACHE_MAX_ITEMS:  # keep memory bounded
            self._memory.pop(next(iter(self._memory)))
        self._memory[key] = (time.time() + CACHE_TTL_SECONDS, value)
