import logging
import os
import time
from typing import Dict, Optional

import torch

logger = logging.getLogger(__name__)

API_MAX_RETRIES = 4
API_BACKOFF_BASE = 1.5
API_TIMEOUT_SECONDS = 60.0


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
        self.stats: Dict[str, int] = {
            "calls": 0,
            "truncated_prompts": 0,
            "max_prompt_chars": 0,
            "api_failures": 0,
        }

    def telemetry(self) -> Dict[str, int]:
        return dict(self.stats)

    def _record_prompt(self, prompt: str, *, truncated: bool = False) -> None:
        self.stats["calls"] += 1
        if truncated:
            self.stats["truncated_prompts"] += 1
        if len(prompt) > self.stats["max_prompt_chars"]:
            self.stats["max_prompt_chars"] = len(prompt)

    def _call_api_with_retry(self, label: str, fn):
        """Run an API call with exponential backoff. Returns '' if all retries
        fail, and increments stats['api_failures'] in that case."""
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
        self.stats["api_failures"] += 1
        logger.error(
            "%s call exhausted retries; returning empty answer. Last error: %s",
            label, last_exc,
        )
        return ""

    def generate(
        self, prompt: str, system_prompt: Optional[str] = None
    ) -> str:
        self._record_prompt(prompt)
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
        raise ValueError(
            f"Unknown generator model: '{self.model}'. "
            "Use 'local', a HuggingFace model id ('org/name'), or a recognized "
            "API prefix ('gpt-', 'o1-', 'claude-', 'deepseek-')."
        )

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
            # Keep the question (at the prompt tail) intact when truncation
            # fires: drop tokens from the beginning of the context instead.
            self._local_tokenizer.truncation_side = "left"
            self._local_model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
            self._local_model.to(device)
            self._local_model.eval()

        full_prompt = prompt
        if system_prompt:
            full_prompt = f"{system_prompt}\n\n{prompt}"

        raw_len = len(
            self._local_tokenizer.encode(full_prompt, add_special_tokens=False)
        )
        was_truncated = raw_len > 512
        if was_truncated:
            self.stats["truncated_prompts"] += 1
            logger.debug(
                "Prompt truncated: %d tokens > 512 max for %s",
                raw_len, model_name,
            )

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

        return self._call_api_with_retry("OpenAI", _call)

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

        return self._call_api_with_retry("DeepSeek", _call)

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

        return self._call_api_with_retry("Anthropic", _call)
