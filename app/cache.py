import hashlib
import json
import time

import redis

from app.config import SYSTEM_PROMPT

CACHE_TTL_SECONDS = 24 * 60 * 60
MEMORY_CACHE_MAX_ITEMS = 500


class ResponseCache:
    """Caches answers by prompt for 24 hours.

    The key is the prompt with case and spacing normalised, plus the system prompt.
    Hits and misses are counted since start-up (GET /cache/stats).

    Uses Redis when it is reachable. When it is not (for example on a free host
    with no Redis server), it falls back to an in-process dictionary with the same
    TTL, so repeated prompts are still served for $0 on a single instance.
    """

    def __init__(self, url: str, system_prompt: str = SYSTEM_PROMPT):
        self._memory: dict[str, tuple[float, str]] = {}
        self.system_prompt = system_prompt
        self.hits = 0
        self.misses = 0
        self.client = None
        self.backend = "memory"
        url = (url or "").strip().strip('"').strip("'")
        try:
            # A hosted Redis (e.g. Upstash, rediss://) is across the internet, so allow a few seconds.
            client = redis.Redis.from_url(
                url, decode_responses=True, socket_timeout=3, socket_connect_timeout=3
            )
            client.ping()
            self.client = client
            self.backend = "redis"
        except ValueError:
            print("[gateway] REDIS_URL is not a valid redis:// or rediss:// URL", flush=True)
        except redis.RedisError as exc:
            print(f"[gateway] could not reach Redis: {exc}", flush=True)
        print(f"[gateway] response cache backend: {self.backend}", flush=True)

    @staticmethod
    def normalise(prompt: str) -> str:
        """'  What is an API? ' and 'what is an   api?' are the same question."""
        return " ".join(prompt.split()).casefold()

    def make_key(self, prompt: str) -> str:
        # The system prompt is part of the key: change it and old answers are no longer reused.
        payload = json.dumps({"system": self.system_prompt, "prompt": self.normalise(prompt)})
        digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        return f"llm-cache:v2:{digest}"

    def get(self, prompt: str) -> dict | None:
        value = self._lookup(self.make_key(prompt))
        if value is None:
            self.misses += 1
        else:
            self.hits += 1
        return value

    def stats(self) -> dict:
        lookups = self.hits + self.misses
        return {"backend": self.backend, "hits": self.hits, "misses": self.misses,
                "hit_rate": round(self.hits / lookups, 4) if lookups else 0.0}

    def _lookup(self, key: str) -> dict | None:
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
