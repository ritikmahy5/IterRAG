import logging
import os
import time
from typing import Optional

import torch

logger = logging.getLogger(__name__)

API_MAX_RETRIES = 4
API_BACKOFF_BASE = 1.5
API_TIMEOUT_SECONDS = 60.0


def _call_with_retry(label: str, fn):
    """Run a single API call with exponential backoff on transient errors.

    Returns the call's return value on success, or '' if every retry failed —
    callers should treat empty string as an error sentinel.
    """
    last_exc: Optional[BaseException] = None
    for attempt in range(API_MAX_RETRIES):
        try:
            return fn()
        except Exception as exc:
            last_exc = exc
            if attempt + 1 >= API_MAX_RETRIES:
                break
            delay = API_BACKOFF_BASE ** attempt
            logger.warning(
                "%s call failed (attempt %d/%d): %s — retrying in %.1fs",
                label, attempt + 1, API_MAX_RETRIES, exc, delay,
            )
            time.sleep(delay)
    logger.error(
        "%s call exhausted retries; returning empty answer. Last error: %s",
        label, last_exc,
    )
    return ""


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
        return self._generate_hf_inner(
            model_name="google/flan-t5-small",
            prompt=prompt,
            system_prompt=system_prompt,
        )

    def _generate_huggingface(
        self, prompt: str, system_prompt: Optional[str] = None
    ) -> str:
        return self._generate_hf_inner(
            model_name=self.model,
            prompt=prompt,
            system_prompt=system_prompt,
        )

    def _generate_hf_inner(
        self,
        model_name: str,
        prompt: str,
        system_prompt: Optional[str] = None,
    ) -> str:
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        device = "cuda" if torch.cuda.is_available() else "cpu"

        if self._local_model is None:
            self._local_tokenizer = AutoTokenizer.from_pretrained(model_name)
            self._local_model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
            self._local_model.to(device)
            self._local_model.eval()

        full_prompt = prompt
        if system_prompt:
            full_prompt = f"{system_prompt}\n\n{prompt}"

        inputs = self._local_tokenizer(
            full_prompt,
            return_tensors="pt",
            max_length=512,
            truncation=True,
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}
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

        client = OpenAI(
            api_key=os.environ.get("OPENAI_API_KEY"),
            timeout=API_TIMEOUT_SECONDS,
        )
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        def _call():
            response = client.chat.completions.create(
                model=self.model,
                messages=messages,
                max_tokens=self.max_tokens,
                temperature=self.temperature,
            )
            return response.choices[0].message.content.strip()

        return _call_with_retry("OpenAI", _call)

    def _generate_deepseek(
        self, prompt: str, system_prompt: Optional[str] = None
    ) -> str:
        from openai import OpenAI

        client = OpenAI(
            api_key=os.environ.get("DEEPSEEK_API_KEY"),
            base_url="https://api.deepseek.com",
            timeout=API_TIMEOUT_SECONDS,
        )
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        def _call():
            response = client.chat.completions.create(
                model=self.model,
                messages=messages,
                max_tokens=self.max_tokens,
                temperature=self.temperature,
            )
            return response.choices[0].message.content.strip()

        return _call_with_retry("DeepSeek", _call)

    def _generate_anthropic(
        self, prompt: str, system_prompt: Optional[str] = None
    ) -> str:
        from anthropic import Anthropic

        client = Anthropic(
            api_key=os.environ.get("ANTHROPIC_API_KEY"),
            timeout=API_TIMEOUT_SECONDS,
        )

        def _call():
            response = client.messages.create(
                model=self.model,
                max_tokens=self.max_tokens,
                temperature=self.temperature,
                system=system_prompt or "",
                messages=[{"role": "user", "content": prompt}],
            )
            return response.content[0].text.strip()

        return _call_with_retry("Anthropic", _call)
