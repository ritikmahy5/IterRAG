import torch
import torch.nn as nn


def plan_generation_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    ignore_index: int = -100,
    label_smoothing: float = 0.0,
) -> torch.Tensor:
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()

    loss = nn.CrossEntropyLoss(
        ignore_index=ignore_index,
        label_smoothing=label_smoothing,
    )(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))

    return loss
