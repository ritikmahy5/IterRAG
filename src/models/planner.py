import logging
from dataclasses import dataclass
from typing import List, Literal

import torch
import torch.nn as nn
from transformers import AutoTokenizer, T5ForConditionalGeneration

logger = logging.getLogger(__name__)


@dataclass
class PlanStep:
    sub_query: str
    retriever_type: Literal["dense", "sparse", "hybrid"]
    fusion_weight: float


class Planner(nn.Module):
    def __init__(
        self,
        backbone: str = "t5-small",
        max_input_length: int = 512,
        max_plan_length: int = 256,
        max_plan_steps: int = 5,
    ):
        super().__init__()
        self.backbone_name = backbone
        self.max_input_length = max_input_length
        self.max_plan_length = max_plan_length
        self.max_plan_steps = max_plan_steps
        self.tokenizer = AutoTokenizer.from_pretrained(backbone)
        self.model = T5ForConditionalGeneration.from_pretrained(backbone)
        if hasattr(self.model.config, "tie_word_embeddings"):
            self.model.config.tie_word_embeddings = False

    def forward(self, input_ids: torch.Tensor, **kwargs):
        return self.model(input_ids=input_ids, **kwargs)

    def generate_plan(self, query: str, beam_size: int = 3) -> str:
        inputs = self.tokenizer(
            query,
            return_tensors="pt",
            max_length=self.max_input_length,
            truncation=True,
        )
        device = next(self.model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}
        outputs = self.model.generate(
            **inputs,
            max_length=self.max_plan_length,
            num_beams=beam_size,
            early_stopping=True,
        )
        plan = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        if not plan or "<SUBQ>" not in plan:
            plan = (
                f"<SUBQ> {query} <RET> hybrid <FUSION> 0.5 </S>"
            )
            logger.debug("Planner output invalid, using fallback plan")
        return plan

    def parse_plan(self, plan_text: str) -> List[PlanStep]:
        if not plan_text or not plan_text.strip():
            raise ValueError("plan_text must not be empty")

        steps = []
        segments = plan_text.split("</S>")
        for segment in segments:
            segment = segment.strip()
            if not segment:
                continue

            sub_query = self._extract_tag(segment, "<SUBQ>", "<RET>")
            sub_end = segment.find("<RET>", segment.find("<SUBQ>") + len("<SUBQ>"))
            if sub_end == -1:
                raise ValueError("Missing tag: <RET>")
            remainder = segment[sub_end:]

            ret_str = self._extract_tag(remainder, "<RET>", "<FUSION>")
            ret_end = remainder.find("<FUSION>", len("<RET>"))
            if ret_end == -1:
                raise ValueError("Missing tag: <FUSION>")

            fusion_str = remainder[ret_end + len("<FUSION>"):]

            retriever_type = ret_str.strip()
            if retriever_type not in ("dense", "sparse", "hybrid"):
                raise ValueError(f"Unknown retriever type: {retriever_type}")

            try:
                fusion_weight = float(fusion_str.strip())
            except (ValueError, TypeError):
                logger.warning(
                    "Invalid fusion weight '%s', falling back to 0.5",
                    fusion_str.strip(),
                )
                fusion_weight = 0.5

            if fusion_weight < 0.0 or fusion_weight > 1.0:
                logger.warning(
                    "fusion_weight %.3f out of range [0, 1], clamping",
                    fusion_weight,
                )
                fusion_weight = max(0.0, min(1.0, fusion_weight))

            steps.append(PlanStep(
                sub_query=sub_query.strip(),
                retriever_type=retriever_type,
                fusion_weight=fusion_weight,
            ))

            if len(steps) >= self.max_plan_steps:
                logger.warning(
                    "Reached max_plan_steps (%d), truncating plan",
                    self.max_plan_steps,
                )
                break

        return steps

    def _extract_tag(self, text: str, start_tag: str, end_tag: str | None) -> str:
        start = text.find(start_tag)
        if start == -1:
            raise ValueError(f"Missing tag: {start_tag}")
        start += len(start_tag)
        if end_tag is None:
            return text[start:]
        end = text.find(end_tag, start)
        if end == -1:
            raise ValueError(f"Missing tag: {end_tag}")
        return text[start:end]
