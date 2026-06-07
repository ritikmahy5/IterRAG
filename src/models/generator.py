import logging
import os
from typing import Optional

import torch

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
        self._local_model = None
        self._local_tokenizer = None

    def generate(
        self, prompt: str, system_prompt: Optional[str] = None
    ) -> str:
        if self.model == "local":
            return self._generate_local(prompt, system_prompt)
        if self.model.startswith("deepseek"):
            return self._generate_deepseek(prompt, system_prompt)
        if self.model.startswith("gpt") or self.model.startswith("o1"):
            return self._generate_openai(prompt, system_prompt)
        if self.model.startswith("claude"):
            return self._generate_anthropic(prompt, system_prompt)
        if "/" in self.model:
            return self._generate_huggingface(prompt, system_prompt)
        logger.warning(
            "Unknown model prefix '%s', trying OpenAI-compatible fallback",
            self.model,
        )
        return self._generate_openai(prompt, system_prompt)

    def _generate_local(
        self, prompt: str, system_prompt: Optional[str] = None
    ) -> str:
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        model_name = "google/flan-t5-small"
        if self._local_model is None:
            self._local_tokenizer = AutoTokenizer.from_pretrained(model_name)
            self._local_model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

        full_prompt = prompt
        if system_prompt:
            full_prompt = f"{system_prompt}\n\n{prompt}"

        inputs = self._local_tokenizer(
            full_prompt,
            return_tensors="pt",
            max_length=512,
            truncation=True,
        )
        with torch.no_grad():
            outputs = self._local_model.generate(
                **inputs,
                max_new_tokens=self.max_tokens,
                temperature=self.temperature if self.temperature > 0 else 1.0,
                do_sample=self.temperature > 0,
            )
        return self._local_tokenizer.decode(
            outputs[0], skip_special_tokens=True
        ).strip()

    def _generate_huggingface(
        self, prompt: str, system_prompt: Optional[str] = None
    ) -> str:
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        if self._local_model is None:
            self._local_tokenizer = AutoTokenizer.from_pretrained(self.model)
            self._local_model = AutoModelForSeq2SeqLM.from_pretrained(self.model)

        full_prompt = prompt
        if system_prompt:
            full_prompt = f"{system_prompt}\n\n{prompt}"

        inputs = self._local_tokenizer(
            full_prompt,
            return_tensors="pt",
            max_length=512,
            truncation=True,
        )
        with torch.no_grad():
            outputs = self._local_model.generate(
                **inputs,
                max_new_tokens=self.max_tokens,
                temperature=self.temperature if self.temperature > 0 else 1.0,
                do_sample=self.temperature > 0,
            )
        return self._local_tokenizer.decode(
            outputs[0], skip_special_tokens=True
        ).strip()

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

    def _generate_deepseek(
        self, prompt: str, system_prompt: Optional[str] = None
    ) -> str:
        from openai import OpenAI

        client = OpenAI(
            api_key=os.environ.get("DEEPSEEK_API_KEY"),
            base_url="https://api.deepseek.com",
        )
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
