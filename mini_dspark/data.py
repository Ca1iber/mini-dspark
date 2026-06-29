from __future__ import annotations

import torch


def extract_target_features(
    hidden_states: tuple[torch.Tensor, ...],
    target_layer_ids: tuple[int, ...],
) -> torch.Tensor:
    pieces = []
    for layer_id in target_layer_ids:
        # Hugging Face hidden_states[0] is embedding output. Decoder layer i is
        # stored at hidden_states[i + 1].
        pieces.append(hidden_states[0 if int(layer_id) == -1 else int(layer_id) + 1])
    return torch.cat(pieces, dim=-1)


@torch.no_grad()
def build_online_target_cache(
    target_model,
    input_ids: torch.Tensor,
    *,
    target_layer_ids: tuple[int, ...],
    attention_mask: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    target_model.eval()
    outputs = target_model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        output_hidden_states=True,
        use_cache=False,
    )
    return {
        "target_hidden_states": extract_target_features(
            outputs.hidden_states,
            target_layer_ids,
        ),
        "target_last_hidden_states": outputs.hidden_states[-1],
    }


def tokenize_text_batch(
    tokenizer,
    texts: list[str],
    *,
    max_length: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    batch = tokenizer(
        texts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_length,
        add_special_tokens=True,
    )
    input_ids = batch.input_ids.to(device)
    attention_mask = batch.attention_mask.to(device)
    # This tiny path trains on every non-pad next token. The full repo uses a
    # chat parser so only assistant spans contribute to loss.
    loss_mask = attention_mask.to(torch.float32)
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "loss_mask": loss_mask,
    }
