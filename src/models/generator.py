import logging
import os
from typing import Optional

logger = logging.getLogger(__name__)


class Generator:
    def __init__(
        self,
        model: str = "gpt-3.5-turbo",
        max_tokens: int = 256,
        temperature: float = 0.0,
    ):
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature

    def generate(
        self, prompt: str, system_prompt: Optional[str] = None
    ) -> str:
        if self.model.startswith("gpt") or self.model.startswith("o1"):
            return self._generate_openai(prompt, system_prompt)
        if self.model.startswith("claude"):
            return self._generate_anthropic(prompt, system_prompt)
        logger.warning(
            "Unknown model prefix '%s', trying OpenAI-compatible fallback",
            self.model,
        )
        return self._generate_openai(prompt, system_prompt)

    def _generate_openai(
        self, prompt: str, system_prompt: Optional[str] = None
    ) -> str:
        from openai import OpenAI

        client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        response = client.chat.completions.create(
            model=self.model,
            messages=messages,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
        )
        return response.choices[0].message.content.strip()

    def _generate_anthropic(
        self, prompt: str, system_prompt: Optional[str] = None
    ) -> str:
        from anthropic import Anthropic

        client = Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))
        response = client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            system=system_prompt or "",
            messages=[{"role": "user", "content": prompt}],
        )
        return response.content[0].text.strip()
