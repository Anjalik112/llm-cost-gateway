
import os

from dotenv import load_dotenv
from groq import Groq

from app.config import SYSTEM_PROMPT
from app.providers.base import BaseProvider, LLMResponse

load_dotenv()


class GroqProvider(BaseProvider):
    name = "groq"

    def __init__(self):
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY is not set in .env")
        self.client = Groq(api_key=api_key, timeout=30.0, max_retries=0)
    def generate(self, prompt: str, model: str) -> LLMResponse:
        response = self.client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
        )
        usage = response.usage
        details = getattr(usage, "completion_tokens_details", None)
        reasoning = getattr(details, "reasoning_tokens", 0) or 0
        output = usage.completion_tokens or 0
        if reasoning > output:  # defensive: some APIs report reasoning outside completion_tokens
            output += reasoning
        return LLMResponse(
            text=response.choices[0].message.content,
            input_tokens=usage.prompt_tokens,
            output_tokens=output,
            model=model,
            provider=self.name,
            reasoning_tokens=reasoning,
        )