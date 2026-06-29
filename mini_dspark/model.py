from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import torch
import torch.nn.functional as F
from torch import nn


@dataclass
class MiniDSparkConfig:
    vocab_size: int
    hidden_size: int
    target_hidden_size: int
    target_layer_ids: tuple[int, ...]
    block_size: int = 7
    num_anchors: int = 16
    num_layers: int = 2
    num_heads: int = 8
    intermediate_size: int | None = None
    mask_token_id: int = 0
    enable_confidence_head: bool = True

    @classmethod
    def from_target_config(
        cls,
        target_config,
        *,
        target_layer_ids: Iterable[int],
        block_size: int = 7,
        num_anchors: int = 16,
        num_layers: int = 2,
        mask_token_id: int = 0,
        enable_confidence_head: bool = True,
    ) -> "MiniDSparkConfig":
        target_config = getattr(target_config, "text_config", target_config)
        hidden_size = getattr(target_config, "hidden_size", None)
        if hidden_size is None:
            hidden_size = getattr(target_config, "n_embd")
        num_heads = getattr(target_config, "num_attention_heads", None)
        if num_heads is None:
            num_heads = getattr(target_config, "n_head", 8)
        hidden_size = int(hidden_size)
        num_heads = int(num_heads)
        vocab_size = int(getattr(target_config, "vocab_size"))
        return cls(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            target_hidden_size=hidden_size,
            target_layer_ids=tuple(int(x) for x in target_layer_ids),
            block_size=int(block_size),
            num_anchors=int(num_anchors),
            num_layers=int(num_layers),
            num_heads=num_heads,
            mask_token_id=int(mask_token_id),
            enable_confidence_head=bool(enable_confidence_head),
        )


@dataclass
class MiniDSparkOutput:
    draft_logits: torch.Tensor
    target_ids: torch.Tensor
    eval_mask: torch.Tensor
    block_keep_mask: torch.Tensor
    confidence_logits: torch.Tensor | None = None
    aligned_target_logits: torch.Tensor | None = None


def _sample_anchor_positions(
    *,
    loss_mask: torch.Tensor,
    num_anchors: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    bsz, seq_len = loss_mask.shape
    device = loss_mask.device
    num_candidates = max(seq_len - 1, 0)
    if num_candidates == 0:
        anchors = torch.zeros(bsz, num_anchors, dtype=torch.long, device=device)
        keep = torch.zeros(bsz, num_anchors, dtype=torch.bool, device=device)
        return anchors, keep

    valid = (loss_mask[:, :num_candidates] > 0.5) & (
        loss_mask[:, 1 : num_candidates + 1] > 0.5
    )
    random_rank = torch.rand(bsz, num_candidates, device=device)
    random_rank = torch.where(valid, random_rank, torch.full_like(random_rank, 2.0))
    sorted_idx = random_rank.argsort(dim=1)
    if num_candidates < num_anchors:
        pad = torch.zeros(
            bsz,
            num_anchors - num_candidates,
            dtype=sorted_idx.dtype,
            device=device,
        )
        sorted_idx = torch.cat([sorted_idx, pad], dim=1)
    anchors = sorted_idx[:, :num_anchors].sort(dim=1).values
    keep = torch.arange(num_anchors, device=device).unsqueeze(0) < valid.sum(
        dim=1,
    ).clamp(max=num_anchors).unsqueeze(1)
    anchors = torch.where(keep, anchors, torch.zeros_like(anchors))
    return anchors, keep


def _build_eval_mask(
    *,
    loss_mask: torch.Tensor,
    label_indices: torch.Tensor,
    block_keep_mask: torch.Tensor,
) -> torch.Tensor:
    seq_len = loss_mask.size(1)
    safe_label_indices = label_indices.clamp(max=seq_len - 1)
    target_valid = label_indices < seq_len
    target_loss_mask = torch.gather(
        loss_mask.unsqueeze(1).expand(-1, label_indices.size(1), -1),
        2,
        safe_label_indices,
    )
    eval_mask = target_valid & (target_loss_mask > 0.5)
    eval_mask = eval_mask & block_keep_mask.unsqueeze(-1)
    return eval_mask.to(torch.int64).cumprod(dim=-1).bool()


def _make_train_attention_mask(
    *,
    anchor_positions: torch.Tensor,
    block_keep_mask: torch.Tensor,
    seq_len: int,
    block_size: int,
) -> torch.Tensor:
    bsz, num_blocks = anchor_positions.shape
    device = anchor_positions.device
    q_len = num_blocks * block_size
    kv_len = seq_len + q_len

    q_idx = torch.arange(q_len, device=device)
    kv_idx = torch.arange(kv_len, device=device)
    q_block = q_idx // block_size
    kv_block = (kv_idx - seq_len).clamp_min(0) // block_size
    is_context = kv_idx < seq_len
    is_draft = kv_idx >= seq_len

    masks = []
    for batch_idx in range(bsz):
        anchor = anchor_positions[batch_idx, q_block].unsqueeze(1)
        keep = block_keep_mask[batch_idx, q_block].unsqueeze(1)
        context_ok = is_context.unsqueeze(0) & (kv_idx.unsqueeze(0) < anchor)
        draft_ok = is_draft.unsqueeze(0) & (
            kv_block.unsqueeze(0) == q_block.unsqueeze(1)
        )
        masks.append((context_ok | draft_ok) & keep)
    return torch.stack(masks, dim=0).unsqueeze(1)


def _make_eval_attention_mask(*, context_len: int, block_size: int, device) -> torch.Tensor:
    return torch.ones(1, 1, block_size, context_len + block_size, dtype=torch.bool, device=device)


class MiniDSparkAttention(nn.Module):
    def __init__(self, config: MiniDSparkConfig):
        super().__init__()
        assert config.hidden_size % config.num_heads == 0
        self.num_heads = int(config.num_heads)
        self.head_dim = int(config.hidden_size) // self.num_heads
        self.q_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        self.o_proj = nn.Linear(config.hidden_size, config.hidden_size, bias=False)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, hidden = x.shape
        return x.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

    def forward(
        self,
        draft_states: torch.Tensor,
        context_states: torch.Tensor,
        attn_mask: torch.Tensor,
    ) -> torch.Tensor:
        kv_states = torch.cat([context_states, draft_states], dim=1)
        q = self._split_heads(self.q_proj(draft_states))
        k = self._split_heads(self.k_proj(kv_states))
        v = self._split_heads(self.v_proj(kv_states))
        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=0.0,
            is_causal=False,
        )
        out = out.transpose(1, 2).contiguous().view(
            draft_states.size(0),
            draft_states.size(1),
            -1,
        )
        return self.o_proj(out)


class MiniDSparkLayer(nn.Module):
    def __init__(self, config: MiniDSparkConfig):
        super().__init__()
        ff_dim = int(config.intermediate_size or 4 * config.hidden_size)
        self.attn_norm = nn.LayerNorm(config.hidden_size)
        self.attn = MiniDSparkAttention(config)
        self.mlp_norm = nn.LayerNorm(config.hidden_size)
        self.mlp = nn.Sequential(
            nn.Linear(config.hidden_size, ff_dim),
            nn.SiLU(),
            nn.Linear(ff_dim, config.hidden_size),
        )

    def forward(
        self,
        draft_states: torch.Tensor,
        context_states: torch.Tensor,
        attn_mask: torch.Tensor,
    ) -> torch.Tensor:
        draft_states = draft_states + self.attn(
            self.attn_norm(draft_states),
            context_states,
            attn_mask,
        )
        return draft_states + self.mlp(self.mlp_norm(draft_states))


class MiniDSpark(nn.Module):
    def __init__(self, config: MiniDSparkConfig):
        super().__init__()
        self.config = config
        self.block_size = int(config.block_size)
        self.num_anchors = int(config.num_anchors)
        self.target_layer_ids = tuple(int(x) for x in config.target_layer_ids)
        target_feature_dim = len(self.target_layer_ids) * int(config.target_hidden_size)

        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.target_proj = nn.Linear(target_feature_dim, config.hidden_size, bias=False)
        self.layers = nn.ModuleList(
            [MiniDSparkLayer(config) for _ in range(int(config.num_layers))]
        )
        self.norm = nn.LayerNorm(config.hidden_size)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.confidence_head = (
            nn.Linear(config.hidden_size, 1)
            if bool(config.enable_confidence_head)
            else None
        )

    @torch.no_grad()
    def initialize_from_target(self, target_model) -> None:
        embed = target_model.get_input_embeddings()
        head = target_model.get_output_embeddings()
        if embed is not None and embed.weight.shape == self.embed_tokens.weight.shape:
            self.embed_tokens.weight.copy_(embed.weight)
            self.embed_tokens.weight.requires_grad_(False)
        if head is not None and head.weight.shape == self.lm_head.weight.shape:
            self.lm_head.weight.copy_(head.weight)
            self.lm_head.weight.requires_grad_(False)

    def _forward_backbone(
        self,
        *,
        draft_input_ids: torch.Tensor,
        target_hidden_states: torch.Tensor,
        attn_mask: torch.Tensor,
    ) -> torch.Tensor:
        draft_states = self.embed_tokens(draft_input_ids)
        context_states = self.target_proj(target_hidden_states)
        for layer in self.layers:
            draft_states = layer(draft_states, context_states, attn_mask)
        return self.norm(draft_states)

    def forward(
        self,
        *,
        input_ids: torch.Tensor,
        target_hidden_states: torch.Tensor,
        loss_mask: torch.Tensor,
        target_last_hidden_states: torch.Tensor | None = None,
    ) -> MiniDSparkOutput:
        bsz, seq_len = input_ids.shape
        device = input_ids.device
        anchors, keep = _sample_anchor_positions(
            loss_mask=loss_mask,
            num_anchors=self.num_anchors,
        )
        offsets = torch.arange(1, self.block_size + 1, device=device).view(1, 1, -1)
        label_indices = anchors.unsqueeze(-1) + offsets
        safe_label_indices = label_indices.clamp(max=seq_len - 1)
        target_ids = torch.gather(
            input_ids.unsqueeze(1).expand(-1, self.num_anchors, -1),
            2,
            safe_label_indices,
        )

        draft_input_ids = torch.full(
            (bsz, self.num_anchors * self.block_size),
            int(self.config.mask_token_id),
            dtype=torch.long,
            device=device,
        )
        starts = torch.arange(self.num_anchors, device=device) * self.block_size
        batch_idx = torch.arange(bsz, device=device).unsqueeze(1)
        anchor_tokens = torch.gather(input_ids, 1, anchors)
        draft_input_ids[batch_idx, starts.unsqueeze(0)] = torch.where(
            keep,
            anchor_tokens,
            torch.full_like(anchor_tokens, int(self.config.mask_token_id)),
        )

        attn_mask = _make_train_attention_mask(
            anchor_positions=anchors,
            block_keep_mask=keep,
            seq_len=seq_len,
            block_size=self.block_size,
        )
        hidden = self._forward_backbone(
            draft_input_ids=draft_input_ids,
            target_hidden_states=target_hidden_states,
            attn_mask=attn_mask,
        )
        hidden_4d = hidden.view(bsz, self.num_anchors, self.block_size, -1)
        draft_logits = self.lm_head(hidden_4d)
        confidence_logits = (
            self.confidence_head(hidden_4d).squeeze(-1)
            if self.confidence_head is not None
            else None
        )
        eval_mask = _build_eval_mask(
            loss_mask=loss_mask,
            label_indices=label_indices,
            block_keep_mask=keep,
        )

        aligned_target_logits = None
        if target_last_hidden_states is not None:
            pred_indices = (safe_label_indices - 1).clamp(min=0)
            aligned_hidden = torch.gather(
                target_last_hidden_states.unsqueeze(1).expand(
                    -1,
                    self.num_anchors,
                    -1,
                    -1,
                ),
                2,
                pred_indices.unsqueeze(-1).expand(
                    -1,
                    -1,
                    -1,
                    target_last_hidden_states.size(-1),
                ),
            )
            aligned_target_logits = self.lm_head(aligned_hidden).detach()

        return MiniDSparkOutput(
            draft_logits=draft_logits,
            target_ids=target_ids,
            eval_mask=eval_mask,
            block_keep_mask=keep,
            confidence_logits=confidence_logits,
            aligned_target_logits=aligned_target_logits,
        )

    @torch.inference_mode()
    def propose(
        self,
        *,
        current_token_id: torch.Tensor,
        target_hidden_states: torch.Tensor,
        temperature: float = 0.0,
        confidence_threshold: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        assert current_token_id.shape == (1, 1)
        device = current_token_id.device
        draft_input_ids = torch.full(
            (1, self.block_size),
            int(self.config.mask_token_id),
            dtype=torch.long,
            device=device,
        )
        draft_input_ids[:, 0:1] = current_token_id
        attn_mask = _make_eval_attention_mask(
            context_len=target_hidden_states.size(1),
            block_size=self.block_size,
            device=device,
        )
        hidden = self._forward_backbone(
            draft_input_ids=draft_input_ids,
            target_hidden_states=target_hidden_states,
            attn_mask=attn_mask,
        )
        logits = self.lm_head(hidden)
        if temperature <= 1e-5:
            draft_tokens = logits.argmax(dim=-1)
            draft_probs = F.one_hot(draft_tokens, logits.size(-1)).to(torch.float32)
        else:
            probs = torch.softmax(logits.float() / float(temperature), dim=-1)
            draft_tokens = torch.multinomial(
                probs.view(-1, probs.size(-1)),
                num_samples=1,
            ).view(1, self.block_size)
            draft_probs = probs

        proposal_len = self.block_size
        if self.confidence_head is not None and confidence_threshold > 0.0:
            confidence = self.confidence_head(hidden).squeeze(-1).sigmoid()
            below = (confidence[0] < float(confidence_threshold)).nonzero()
            if below.numel() > 0:
                proposal_len = int(below[0].item())
        return draft_tokens[:, :proposal_len], draft_probs[:, :proposal_len, :]
