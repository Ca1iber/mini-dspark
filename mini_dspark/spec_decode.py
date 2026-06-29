from __future__ import annotations

from types import SimpleNamespace

import torch
import torch.nn.functional as F

from .data import extract_target_features
from .model import MiniDSpark


def _logits_to_probs(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    if temperature <= 1e-5:
        probs = torch.zeros_like(logits, dtype=torch.float32)
        probs.scatter_(-1, logits.argmax(dim=-1, keepdim=True), 1.0)
        return probs
    return torch.softmax(logits.float() / float(temperature), dim=-1)


def _sample_probs(probs: torch.Tensor) -> torch.Tensor:
    return torch.multinomial(probs.view(-1, probs.size(-1)), 1).view(
        *probs.shape[:-1],
    )


def _sample_residual(target_probs: torch.Tensor, draft_probs: torch.Tensor) -> torch.Tensor:
    residual = (target_probs - draft_probs).clamp_min(0.0)
    mass = residual.sum(dim=-1, keepdim=True)
    residual = torch.where(mass <= 1e-8, target_probs, residual)
    residual = residual / residual.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    return _sample_probs(residual)


@torch.inference_mode()
def mini_dspark_generate(
    *,
    target_model,
    draft_model: MiniDSpark,
    input_ids: torch.Tensor,
    max_new_tokens: int = 128,
    temperature: float = 0.0,
    confidence_threshold: float = 0.0,
    eos_token_id: int | None = None,
) -> SimpleNamespace:
    assert input_ids.size(0) == 1, "mini decoder keeps the loop batch-size 1"
    device = input_ids.device
    target_model.eval()
    draft_model.eval()

    prompt_len = input_ids.size(1)
    output_ids = input_ids.clone()
    accepted_counts: list[int] = []
    proposal_lengths: list[int] = []

    # Bootstrap exactly like the full repo: target produces the first token,
    # then DSpark proposes from that current token.
    target_out = target_model(output_ids, output_hidden_states=True, use_cache=False)
    next_token = _sample_probs(_logits_to_probs(target_out.logits[:, -1, :], temperature))
    output_ids = torch.cat([output_ids, next_token.view(1, 1)], dim=1)

    while output_ids.size(1) - prompt_len < max_new_tokens:
        context_out = target_model(output_ids, output_hidden_states=True, use_cache=False)
        target_hidden = extract_target_features(
            context_out.hidden_states,
            draft_model.target_layer_ids,
        )
        target_hidden_before_anchor = target_hidden[:, :-1, :]
        draft_tokens, draft_probs = draft_model.propose(
            current_token_id=output_ids[:, -1:],
            target_hidden_states=target_hidden_before_anchor,
            temperature=temperature,
            confidence_threshold=confidence_threshold,
        )
        proposal_len = int(draft_tokens.size(1))
        if proposal_len == 0:
            target_probs = _logits_to_probs(context_out.logits[:, -1, :], temperature)
            next_token = _sample_probs(target_probs)
            output_ids = torch.cat([output_ids, next_token.view(1, 1)], dim=1)
            proposal_lengths.append(0)
            accepted_counts.append(0)
            continue

        verify_ids = torch.cat([output_ids, draft_tokens], dim=1)
        verify_out = target_model(verify_ids, output_hidden_states=False, use_cache=False)
        start = output_ids.size(1) - 1
        target_probs = _logits_to_probs(
            verify_out.logits[:, start : start + proposal_len + 1, :],
            temperature,
        )

        accepted = 0
        for pos in range(proposal_len):
            token = draft_tokens[:, pos]
            p = target_probs[:, pos, :].gather(-1, token.unsqueeze(-1)).squeeze(-1)
            q = draft_probs[:, pos, :].gather(-1, token.unsqueeze(-1)).squeeze(-1)
            accept_prob = (p / q.clamp_min(1e-8)).clamp(max=1.0)
            if bool((torch.rand((), device=device) < accept_prob[0]).item()):
                accepted += 1
            else:
                break

        committed = []
        if accepted > 0:
            committed.append(draft_tokens[:, :accepted])

        if accepted < proposal_len:
            next_token = _sample_residual(
                target_probs[:, accepted, :],
                draft_probs[:, accepted, :],
            )
        else:
            next_token = _sample_probs(target_probs[:, proposal_len, :])
        committed.append(next_token.view(1, 1))
        output_ids = torch.cat([output_ids, *committed], dim=1)

        proposal_lengths.append(proposal_len)
        accepted_counts.append(accepted)
        if eos_token_id is not None and bool((output_ids[:, prompt_len:] == eos_token_id).any()):
            eos_pos = (output_ids[0, prompt_len:] == eos_token_id).nonzero()[0].item()
            output_ids = output_ids[:, : prompt_len + eos_pos + 1]
            break

    total_proposed = sum(proposal_lengths)
    total_accepted = sum(accepted_counts)
    return SimpleNamespace(
        output_ids=output_ids[:, : prompt_len + max_new_tokens],
        prompt_len=prompt_len,
        proposal_lengths=proposal_lengths,
        accepted_counts=accepted_counts,
        acceptance_rate=(total_accepted / total_proposed if total_proposed else 0.0),
    )
