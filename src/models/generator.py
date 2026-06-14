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
        self._is_encoder_decoder = True
        self._local_device = "cpu"
        self._max_input_tokens = 512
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

    def _load_hf_model(self, model_name: str) -> None:
        """Lazily load an HF model + tokenizer, auto-detecting whether it is an
        encoder-decoder (T5) or a decoder-only causal LM (Qwen/Llama/Mistral/...).

        The two families need different model classes, input formatting (chat
        template for instruct causal LMs), context budgets, and output decoding,
        so the architecture is resolved once from the config and cached on self.
        """
        from transformers import (
            AutoConfig,
            AutoModelForCausalLM,
            AutoModelForSeq2SeqLM,
            AutoTokenizer,
        )

        device = "cuda" if torch.cuda.is_available() else "cpu"
        config = AutoConfig.from_pretrained(model_name)
        self._is_encoder_decoder = bool(getattr(config, "is_encoder_decoder", False))

        tokenizer = AutoTokenizer.from_pretrained(model_name)
        # Keep the question (at the prompt tail) intact when truncation fires:
        # drop tokens from the beginning of the context instead.
        tokenizer.truncation_side = "left"

        if self._is_encoder_decoder:
            self._max_input_tokens = 512
            model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
        else:
            if tokenizer.pad_token_id is None:
                tokenizer.pad_token = tokenizer.eos_token
            # Cap the input budget at the model's positional limit (fallback
            # 4096); our retrieval context is small so this rarely binds.
            max_pos = getattr(config, "max_position_embeddings", None) or 4096
            self._max_input_tokens = min(int(max_pos), 4096)
            # fp16 for GPU inference: hardware-supported on Volta(V100)/Turing(T4)
            # /Ampere/Hopper alike, unlike bf16 which only Ampere+ accelerate.
            dtype = torch.float16 if device == "cuda" else torch.float32
            model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype)

        model.to(device)
        model.eval()
        self._local_tokenizer = tokenizer
        self._local_model = model
        self._local_device = device

    def _build_hf_inputs(self, prompt: str, system_prompt: Optional[str]):
        """Format the prompt for the loaded model and return tokenized inputs
        plus the untruncated token length (for truncation telemetry)."""
        tokenizer = self._local_tokenizer
        if self._is_encoder_decoder:
            text = f"{system_prompt}\n\n{prompt}" if system_prompt else prompt
        elif getattr(tokenizer, "chat_template", None):
            messages = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            messages.append({"role": "user", "content": prompt})
            text = tokenizer.apply_chat_template(
                messages, add_generation_prompt=True, tokenize=False
            )
        else:
            # Base causal LM with no chat template: feed the raw prompt.
            text = f"{system_prompt}\n\n{prompt}" if system_prompt else prompt

        raw_len = len(tokenizer.encode(text, add_special_tokens=False))
        inputs = tokenizer(
            text,
            return_tensors="pt",
            max_length=self._max_input_tokens,
            truncation=True,
        )
        return inputs, raw_len

    def _generate_hf_inner(
        self,
        model_name: str,
        prompt: str,
        system_prompt: Optional[str] = None,
    ) -> str:
        if self._local_model is None:
            self._load_hf_model(model_name)

        inputs, raw_len = self._build_hf_inputs(prompt, system_prompt)
        if raw_len > self._max_input_tokens:
            self.stats["truncated_prompts"] += 1
            logger.debug(
                "Prompt truncated: %d tokens > %d max for %s",
                raw_len, self._max_input_tokens, model_name,
            )

        inputs = {k: v.to(self._local_device) for k, v in inputs.items()}
        gen_kwargs: Dict[str, object] = {
            "max_new_tokens": self.max_tokens,
            "do_sample": self.temperature > 0,
            "pad_token_id": self._local_tokenizer.pad_token_id,
        }
        if self.temperature > 0:
            gen_kwargs["temperature"] = self.temperature

        with torch.no_grad():
            outputs = self._local_model.generate(**inputs, **gen_kwargs)

        if self._is_encoder_decoder:
            generated = outputs[0]
        else:
            # Decoder-only models echo the prompt; keep only new tokens.
            generated = outputs[0][inputs["input_ids"].shape[1]:]
        return self._local_tokenizer.decode(
            generated, skip_special_tokens=True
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
