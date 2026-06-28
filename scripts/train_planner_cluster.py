#!/usr/bin/env python3
"""Cluster training script for IterRAG planner on H200 GPU.

Usage:
    python scripts/train_planner_cluster.py                          # default: 2 epochs, H200
    python scripts/train_planner_cluster.py --epochs 5 --batch 32   # custom
    sbatch scripts/slurm_train.sh                                    # SLURM submission

Requires: data/hotpotqa/hotpot_train_v1.1.json (90,447 examples)
Output:   checkpoints/planner_h200/ (best + final checkpoints)
"""

import argparse
import json
import logging
import math
import os
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


# ---------------------------------------------------------------------------
# Data generation
# ---------------------------------------------------------------------------

PLAN_PROMPT = """<SUBQ> {question} <RET> {ret_type} <FUSION> {weight:.1f} </S>"""


def generate_plans(data_path: str, output_path: str) -> str:
    data = json.loads(Path(data_path).read_text())
    examples = []

    for item in data:
        question = item.get("question", "")
        supporting = item.get("supporting_facts", [])
        seen = []
        for title, _ in supporting:
            if title not in seen:
                seen.append(title)

        plan_parts = []
        for j, title in enumerate(seen):
            wt = 0.7 - (j * 0.15)
            wt = max(0.2, wt)
            ret = "hybrid" if j == 0 else "sparse"
            sub_q = question if j == 0 else f"What does {title} say about this?"
            plan_parts.append(PLAN_PROMPT.format(question=sub_q, ret_type=ret, weight=wt))

        if not plan_parts:
            plan_parts.append(PLAN_PROMPT.format(question=question, ret_type="hybrid", weight=0.5))

        examples.append({
            "id": item.get("_id", ""),
            "question": question,
            "plan": "".join(plan_parts),
        })

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(examples, f)
    logger.info("Generated %d plan traces -> %s", len(examples), output_path)
    return output_path


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class PlanDataset(Dataset):
    def __init__(self, data_path, tokenizer, max_input=256, max_target=128):
        self.tokenizer = tokenizer
        self.max_input = max_input
        self.max_target = max_target
        with open(data_path) as f:
            self.data = json.load(f)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        inputs = self.tokenizer(
            item["question"], max_length=self.max_input, truncation=True,
            padding="max_length", return_tensors="pt",
        )
        targets = self.tokenizer(
            item["plan"], max_length=self.max_target, truncation=True,
            padding="max_length", return_tensors="pt",
        )
        labels = targets["input_ids"].squeeze(0)
        labels[labels == self.tokenizer.pad_token_id] = -100
        return {
            "input_ids": inputs["input_ids"].squeeze(0),
            "attention_mask": inputs["attention_mask"].squeeze(0),
            "labels": labels,
        }


def collate(batch):
    return {
        "input_ids": torch.stack([b["input_ids"] for b in batch]),
        "attention_mask": torch.stack([b["attention_mask"] for b in batch]),
        "labels": torch.stack([b["labels"] for b in batch]),
    }


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train(args):
    from transformers import T5ForConditionalGeneration, T5Tokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Device: %s", device)
    if torch.cuda.is_available():
        logger.info("GPU: %s (%.1f GB)", torch.cuda.get_device_name(0),
                     torch.cuda.get_device_properties(0).total_memory / 1e9)

    # Generate plan data
    plan_path = Path(args.output_dir) / "plan_data.json"
    if not plan_path.exists():
        logger.info("Generating plan traces from %s", args.data_path)
        plan_path = generate_plans(args.data_path, str(plan_path))
    else:
        logger.info("Using existing plan data: %s", plan_path)

    # Load model
    logger.info("Loading T5-small...")
    tokenizer = T5Tokenizer.from_pretrained("t5-small")
    model = T5ForConditionalGeneration.from_pretrained("t5-small")
    model.to(device)

    # Dataset
    dataset = PlanDataset(str(plan_path), tokenizer, args.max_input, args.max_target)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                        collate_fn=collate, num_workers=args.workers,
                        pin_memory=(device.type == "cuda"))
    logger.info("Dataset: %d examples, %d batches/epoch", len(dataset), len(loader))

    # Optimizer + scheduler
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    total_steps = len(loader) * args.epochs // args.grad_accum
    warmup = min(args.warmup, total_steps // 4)

    def lr_fn(step):
        if step < warmup:
            return step / max(1, warmup)
        progress = (step - warmup) / max(1, total_steps - warmup)
        return 0.5 * (1 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_fn)
    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None

    # Training loop
    best_loss = float("inf")
    global_step = 0
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(args.epochs):
        model.train()
        epoch_loss = 0.0
        optimizer.zero_grad()
        t0 = time.time()

        pbar = tqdm(loader, desc=f"Epoch {epoch+1}/{args.epochs}")
        for step, batch in enumerate(pbar):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            with torch.amp.autocast("cuda" if device.type == "cuda" else "cpu"):
                outputs = model(input_ids=input_ids, attention_mask=attention_mask,
                                labels=labels)
                loss = outputs.loss / args.grad_accum

            if scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            epoch_loss += loss.item() * args.grad_accum

            if (step + 1) % args.grad_accum == 0:
                if scaler:
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                if scaler:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1

            pbar.set_postfix({
                "loss": f"{loss.item() * args.grad_accum:.4f}",
                "lr": f"{scheduler.get_last_lr()[0]:.2e}",
            })

        avg_loss = epoch_loss / len(loader)
        elapsed = time.time() - t0
        logger.info("Epoch %d done | loss=%.4f | time=%.1fm",
                     epoch + 1, avg_loss, elapsed / 60)

        # Save checkpoint every epoch
        ckpt_dir = out_dir / f"epoch_{epoch+1}"
        model.save_pretrained(str(ckpt_dir))
        tokenizer.save_pretrained(str(ckpt_dir))
        logger.info("Saved: %s", ckpt_dir)

        if avg_loss < best_loss:
            best_loss = avg_loss
            best_dir = out_dir / "best"
            model.save_pretrained(str(best_dir))
            tokenizer.save_pretrained(str(best_dir))

    # Final checkpoint
    final_dir = out_dir / "final"
    model.save_pretrained(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    logger.info("Training complete. Best loss=%.4f", best_loss)
    logger.info("Checkpoints -> %s", out_dir)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Train IterRAG planner on cluster")
    parser.add_argument("--data_path", default="data/hotpotqa/hotpot_train_v1.1.json")
    parser.add_argument("--output_dir", default="checkpoints/planner_h200")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--grad_accum", type=int, default=1,
                        help="Gradient accumulation steps")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--wd", type=float, default=0.01)
    parser.add_argument("--warmup", type=int, default=500)
    parser.add_argument("--max_input", type=int, default=256)
    parser.add_argument("--max_target", type=int, default=128)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    t_start = time.time()
    train(args)
    logger.info("Total wall time: %.1f minutes", (time.time() - t_start) / 60)


if __name__ == "__main__":
    main()
