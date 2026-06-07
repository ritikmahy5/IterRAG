import json
import os
import tempfile

import pytest
import torch
from transformers import T5Tokenizer

from src.training.losses import plan_generation_loss
from src.training.planner_trainer import PlanDataset, collate_batch


@pytest.fixture
def hotpotqa_sample():
    return [{
        "_id": "q1",
        "question": "Who wrote 1984 and where was the author born?",
        "answer": "George Orwell, Motihari",
        "type": "bridge",
        "supporting_facts": [["1984 (novel)", 0], ["George Orwell", 2]],
        "context": [
            ["1984 (novel)", [
                "1984 is a dystopian novel.", "It was written by George Orwell."
            ]],
            ["George Orwell", [
                "George Orwell was born in Motihari, India.",
            ]],
        ],
    }, {
        "_id": "q2",
        "question": "What is the capital of France?",
        "answer": "Paris",
        "type": "inference",
        "supporting_facts": [["France", 1]],
        "context": [
            ["France", [
                "France is a country in Europe.", "Paris is its capital."
            ]],
        ],
    }]


class TestPlanDataGeneration:
    def test_rule_based_plan_generation(self, hotpotqa_sample):
        from scripts.generate_plan_data import create_rule_based_plans

        path = tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", delete=False
        )
        json.dump(hotpotqa_sample, path)
        path.close()

        output = tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", delete=False
        )
        output.close()

        result_path = create_rule_based_plans(path.name, output.name)
        assert os.path.exists(result_path)

        with open(result_path) as f:
            plans = json.load(f)
        assert len(plans) == 2
        assert all("<SUBQ>" in p["plan"] for p in plans)
        assert all("<RET>" in p["plan"] for p in plans)
        assert all("<FUSION>" in p["plan"] for p in plans)
        assert all("</S>" in p["plan"] for p in plans)

        assert plans[0]["question"] == hotpotqa_sample[0]["question"]

        os.unlink(path.name)
        os.unlink(output.name)

    def test_single_fact_question(self):
        from scripts.generate_plan_data import create_rule_based_plans

        data = [{
            "_id": "s1",
            "question": "Who wrote Harry Potter?",
            "answer": "J.K. Rowling",
            "supporting_facts": [["Harry Potter", 0]],
            "context": [["Harry Potter", ["J.K. Rowling wrote Harry Potter."]]],
        }]
        path = tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", delete=False
        )
        json.dump(data, path)
        path.close()

        output = tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", delete=False
        )
        output.close()

        result_path = create_rule_based_plans(path.name, output.name)
        with open(result_path) as f:
            plans = json.load(f)
        assert len(plans) == 1
        assert "dense" in plans[0]["plan"]

        os.unlink(path.name)
        os.unlink(output.name)


class TestPlanDataset:
    @pytest.fixture
    def plan_data_file(self):
        data = [{
            "id": "q1",
            "question": "Who wrote 1984?",
            "plan": "<SUBQ> 1984 novel <RET> dense <FUSION> 0.7 </S>",
        }, {
            "id": "q2",
            "question": "When was Einstein born?",
            "plan": "<SUBQ> Einstein birth <RET> sparse <FUSION> 0.3 </S>",
        }]
        path = tempfile.NamedTemporaryFile(
            mode="w", suffix=".json", delete=False
        )
        json.dump(data, path)
        path.close()
        yield path.name
        os.unlink(path.name)

    @pytest.fixture
    def tokenizer(self):
        return T5Tokenizer.from_pretrained("t5-small")

    def test_dataset_length(self, plan_data_file, tokenizer):
        ds = PlanDataset(plan_data_file, tokenizer)
        assert len(ds) == 2

    def test_getitem_structure(self, plan_data_file, tokenizer):
        ds = PlanDataset(plan_data_file, tokenizer)
        item = ds[0]
        assert "input_ids" in item
        assert "attention_mask" in item
        assert "labels" in item
        assert item["input_ids"].dim() == 1

    def test_labels_padding_masked(self, plan_data_file, tokenizer):
        ds = PlanDataset(
            plan_data_file,
            tokenizer,
            max_target_length=128,
        )
        item = ds[0]
        non_pad_labels = item["labels"][item["labels"] != -100]
        assert len(non_pad_labels) > 0

    def test_collate_batch(self, plan_data_file, tokenizer):
        ds = PlanDataset(plan_data_file, tokenizer)
        batch = collate_batch([ds[0], ds[1]])
        assert batch["input_ids"].shape[0] == 2
        assert batch["labels"].shape[0] == 2


class TestPlanGenerationLoss:
    def test_loss_scalar_output(self):
        logits = torch.randn(2, 20, 32128)
        labels = torch.randint(0, 1000, (2, 20))
        loss = plan_generation_loss(logits, labels)
        assert loss.dim() == 0
        assert loss.item() > 0

    def test_loss_with_ignore_index(self):
        logits = torch.randn(1, 10, 32128)
        labels = torch.tensor([[5, 7, -100, -100, -100, -100, -100, -100, -100, -100]])
        loss = plan_generation_loss(logits, labels, ignore_index=-100)
        assert loss.dim() == 0

    def test_loss_with_label_smoothing(self):
        logits = torch.randn(1, 10, 32128)
        labels = torch.randint(0, 1000, (1, 10))
        loss_no_smooth = plan_generation_loss(logits, labels, label_smoothing=0.0)
        loss_smooth = plan_generation_loss(logits, labels, label_smoothing=0.1)
        assert loss_no_smooth.item() != loss_smooth.item()

    def test_loss_shift_excludes_bos(self):
        logits = torch.randn(2, 5, 1000)
        labels = torch.randint(0, 1000, (2, 5))
        labels[:, 0] = 0
        loss = plan_generation_loss(logits, labels)
        assert loss.item() > 0
