from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .model import MiniDSparkOutput


@dataclass
class MiniDSparkLossConfig:
    ce_alpha: float = 0.1
    l1_alpha: float = 0.9
    confidence_alpha: float = 1.0
    loss_decay_gamma: float | None = 4.0


def _weights(eval_mask: torch.Tensor, gamma: float | None) -> torch.Tensor:
    weight = eval_mask.float()
    if gamma is None or gamma <= 0:
        return weight
    block_size = eval_mask.size(-1)
    pos = torch.arange(block_size, device=eval_mask.device).view(1, 1, -1)
    return weight * torch.exp(-pos.float() / float(gamma))


def _accept_rate(
    draft_logits: torch.Tensor,
    target_logits: torch.Tensor | None,
) -> torch.Tensor | None:
    if target_logits is None:
        return None
    draft_probs = torch.softmax(draft_logits.float(), dim=-1)
    target_probs = torch.softmax(target_logits.float(), dim=-1)
    return (1.0 - 0.5 * (draft_probs - target_probs).abs().sum(dim=-1)).clamp(0, 1)


def compute_mini_dspark_loss(
    outputs: MiniDSparkOutput,
    config: MiniDSparkLossConfig = MiniDSparkLossConfig(),
) -> tuple[torch.Tensor, dict[str, float]]:
    vocab_size = outputs.draft_logits.size(-1)
    weight = _weights(outputs.eval_mask, config.loss_decay_gamma)
    den = weight.sum().clamp_min(1.0)

    ce = F.cross_entropy(
        outputs.draft_logits.reshape(-1, vocab_size),
        outputs.target_ids.reshape(-1),
        reduction="none",
    ).view_as(outputs.target_ids)
    ce_loss = (ce * weight).sum() / den

    accept_rate = _accept_rate(outputs.draft_logits, outputs.aligned_target_logits)
    l1_loss = outputs.draft_logits.new_zeros(())
    if config.l1_alpha > 0:
        if outputs.aligned_target_logits is None:
            raise ValueError("target logits are required when l1_alpha > 0")
        l1 = (
            torch.softmax(outputs.draft_logits.float(), dim=-1)
            - torch.softmax(outputs.aligned_target_logits.float(), dim=-1)
        ).abs().sum(dim=-1)
        l1_loss = (l1 * weight).sum() / den

    confidence_loss = outputs.draft_logits.new_zeros(())
    if outputs.confidence_logits is not None and config.confidence_alpha > 0:
        if accept_rate is None:
            raise ValueError("target logits are required for confidence training")
        confidence_loss = (
            F.binary_cross_entropy_with_logits(
                outputs.confidence_logits.float(),
                accept_rate.detach(),
                reduction="none",
            )
            * weight
        ).sum() / den

    loss = (
        float(config.ce_alpha) * ce_loss
        + float(config.l1_alpha) * l1_loss
        + float(config.confidence_alpha) * confidence_loss
    )
    stats = {
        "loss": float(loss.detach().cpu()),
        "ce": float(ce_loss.detach().cpu()),
        "l1": float(l1_loss.detach().cpu()),
        "confidence": float(confidence_loss.detach().cpu()),
        "tokens": float(weight.sum().detach().cpu()),
    }
    if accept_rate is not None:
        valid = outputs.eval_mask.float()
        stats["accept_rate_proxy"] = float(
            ((accept_rate * valid).sum() / valid.sum().clamp_min(1.0)).detach().cpu()
        )
    return loss, stats
