import json
import logging
import math
from pathlib import Path
from typing import Dict, Optional

import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from src.models.planner import Planner
from src.training.losses import plan_generation_loss

logger = logging.getLogger(__name__)


class PlanDataset(Dataset):
    def __init__(
        self,
        data_path: str,
        tokenizer,
        max_input_length: int = 512,
        max_target_length: int = 256,
    ):
        self.tokenizer = tokenizer
        self.max_input_length = max_input_length
        self.max_target_length = max_target_length
        with open(data_path) as f:
            self.data = json.load(f)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        question = item["question"]
        plan = item["plan"]

        inputs = self.tokenizer(
            question,
            max_length=self.max_input_length,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )
        targets = self.tokenizer(
            plan,
            max_length=self.max_target_length,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )

        labels = targets["input_ids"].squeeze(0)
        labels[labels == self.tokenizer.pad_token_id] = -100

        return {
            "input_ids": inputs["input_ids"].squeeze(0),
            "attention_mask": inputs["attention_mask"].squeeze(0),
            "labels": labels,
        }


def collate_batch(batch):
    input_ids = torch.stack([item["input_ids"] for item in batch])
    attention_mask = torch.stack([item["attention_mask"] for item in batch])
    labels = torch.stack([item["labels"] for item in batch])
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
    }


def train_planner(
    backbone: str = "t5-small",
    train_data_path: str = "data/plans/hotpotqa_train_plans.json",
    val_data_path: Optional[str] = None,
    output_dir: str = "checkpoints/planner",
    max_input_length: int = 512,
    max_target_length: int = 256,
    batch_size: int = 8,
    gradient_accumulation_steps: int = 2,
    learning_rate: float = 3e-4,
    warmup_steps: int = 500,
    max_epochs: int = 5,
    weight_decay: float = 0.01,
    label_smoothing: float = 0.0,
    max_grad_norm: float = 1.0,
    log_interval: int = 50,
    device: Optional[str] = None,
) -> Dict[str, float]:
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    logger.info("Training planner (backbone=%s) on %s", backbone, device)

    planner = Planner(
        backbone=backbone,
        max_input_length=max_input_length,
        max_plan_length=max_target_length,
    )

    train_dataset = PlanDataset(
        train_data_path,
        planner.tokenizer,
        max_input_length=max_input_length,
        max_target_length=max_target_length,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_batch,
    )

    val_loader = None
    if val_data_path:
        val_dataset = PlanDataset(
            val_data_path,
            planner.tokenizer,
            max_input_length=max_input_length,
            max_target_length=max_target_length,
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=collate_batch,
        )

    planner.model.to(device)
    optimizer = torch.optim.AdamW(
        planner.model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )

    total_steps = len(train_loader) * max_epochs // gradient_accumulation_steps

    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    best_val_loss = float("inf")
    global_step = 0
    metrics = {"train_loss": [], "val_loss": [], "best_val_loss": float("inf")}

    for epoch in range(max_epochs):
        planner.model.train()
        epoch_loss = 0.0
        optimizer.zero_grad()

        progress = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{max_epochs}")
        for step, batch in enumerate(progress):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            outputs = planner.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
            )
            loss = outputs.loss

            if label_smoothing > 0:
                loss = plan_generation_loss(
                    outputs.logits,
                    labels,
                    label_smoothing=label_smoothing,
                )

            loss = loss / gradient_accumulation_steps
            loss.backward()

            epoch_loss += loss.item() * gradient_accumulation_steps

            if (step + 1) % gradient_accumulation_steps == 0:
                torch.nn.utils.clip_grad_norm_(
                    planner.model.parameters(), max_grad_norm
                )
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1

            progress.set_postfix({
                "loss": f"{loss.item() * gradient_accumulation_steps:.4f}",
                "lr": f"{scheduler.get_last_lr()[0]:.2e}",
            })

            if global_step > 0 and global_step % log_interval == 0:
                avg = sum(metrics["train_loss"][-log_interval:]) / log_interval
                logger.info(
                    "Step %d: train_loss=%.4f lr=%.2e",
                    global_step, avg, scheduler.get_last_lr()[0],
                )

        avg_epoch_loss = epoch_loss / len(train_loader)
        metrics["train_loss"].append(avg_epoch_loss)
        logger.info(
            "Epoch %d complete: train_loss=%.4f", epoch + 1, avg_epoch_loss
        )

        if val_loader:
            val_loss = _validate(planner, val_loader, device, label_smoothing)
            metrics["val_loss"].append(val_loss)
            logger.info("Epoch %d val_loss=%.4f", epoch + 1, val_loss)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                metrics["best_val_loss"] = best_val_loss
                _save_checkpoint(planner, output_dir, "best")
        else:
            _save_checkpoint(planner, output_dir, f"epoch_{epoch + 1}")

    _save_checkpoint(planner, output_dir, "final")
    logger.info("Training complete. Final loss: %.4f", avg_epoch_loss)

    return metrics


def _validate(
    planner: Planner,
    val_loader: DataLoader,
    device: str,
    label_smoothing: float = 0.0,
) -> float:
    planner.model.eval()
    total_loss = 0.0

    with torch.no_grad():
        for batch in val_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            outputs = planner.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
            )
            loss = outputs.loss
            if label_smoothing > 0:
                loss = plan_generation_loss(
                    outputs.logits, labels, label_smoothing=label_smoothing
                )
            total_loss += loss.item()

    return total_loss / len(val_loader)


def _save_checkpoint(planner: Planner, output_dir: str, tag: str):
    path = Path(output_dir) / tag
    path.mkdir(parents=True, exist_ok=True)
    planner.model.save_pretrained(str(path))
    planner.tokenizer.save_pretrained(str(path))
    logger.info("Saved checkpoint: %s", path)
