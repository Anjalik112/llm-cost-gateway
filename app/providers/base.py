from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass
class LLMResponse:
    text: str
    input_tokens: int
    output_tokens: int
    model: str
    provider: str
    # Hidden "thinking" tokens. They are billed as output tokens and already included in
    # output_tokens; kept separately so the evals can show how much of the bill they are.
    reasoning_tokens: int = 0


class BaseProvider(ABC):
    name: str

    @abstractmethod
    def generate(self, prompt: str, model: str) -> LLMResponse:
        ...