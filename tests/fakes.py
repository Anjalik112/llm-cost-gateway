from app.providers.base import BaseProvider, LLMResponse


class FakeProvider(BaseProvider):
    def __init__(self, name: str, fail: bool = False):
        self.name = name
        self.fail = fail
        self.calls = []

    def generate(self, prompt: str, model: str) -> LLMResponse:
        self.calls.append(model)
        if self.fail:
            raise ConnectionError(f"{self.name} is down")
        return LLMResponse(
            text=f"answer from {model}",
            input_tokens=10,
            output_tokens=20,
            model=model,
            provider=self.name,
        )


class FakeCache:
    def __init__(self):
        self.store = {}
        self.hits = 0
        self.misses = 0

    def get(self, prompt: str) -> dict | None:
        value = self.store.get(prompt)
        if value is None:
            self.misses += 1
        else:
            self.hits += 1
        return value

    def stats(self) -> dict:
        return {"backend": "fake", "hits": self.hits, "misses": self.misses}

    def set(self, prompt: str, data: dict) -> None:
        self.store[prompt] = data