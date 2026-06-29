from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.optim import AdamW
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from mini_dspark.data import build_online_target_cache, tokenize_text_batch
from mini_dspark.loss import MiniDSparkLossConfig, compute_mini_dspark_loss
from mini_dspark.model import MiniDSpark, MiniDSparkConfig


DEFAULT_TEXTS = [
    "Speculative decoding uses a small draft model to propose tokens.",
    "The target model verifies the draft prefix with rejection sampling.",
    "DSpark trains block proposals from cached target hidden states.",
    "A tiny implementation should keep the tensor path easy to inspect.",
]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", default="sshleifer/tiny-gpt2")
    parser.add_argument("--texts", default=None)
    parser.add_argument("--output", default="mini_dspark_ckpt.pt")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--max-length", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--target-layer-ids", default="0")
    parser.add_argument("--block-size", type=int, default=4)
    parser.add_argument("--num-anchors", type=int, default=8)
    parser.add_argument("--num-layers", type=int, default=1)
    return parser.parse_args()


def load_texts(path: str | None) -> list[str]:
    if path is None:
        return DEFAULT_TEXTS
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(line)
    if not rows:
        raise ValueError(f"no non-empty lines found in {path}")
    return rows


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    target_layer_ids = tuple(int(x) for x in args.target_layer_ids.split(",") if x)

    tokenizer = AutoTokenizer.from_pretrained(args.target)
    target_config = AutoConfig.from_pretrained(args.target)
    target_model = AutoModelForCausalLM.from_pretrained(args.target).to(device).eval()
    for p in target_model.parameters():
        p.requires_grad_(False)

    mask_token_id = tokenizer.pad_token_id
    if mask_token_id is None:
        mask_token_id = tokenizer.eos_token_id or 0
    draft_config = MiniDSparkConfig.from_target_config(
        target_config,
        target_layer_ids=target_layer_ids,
        block_size=args.block_size,
        num_anchors=args.num_anchors,
        num_layers=args.num_layers,
        mask_token_id=mask_token_id,
    )
    draft_model = MiniDSpark(draft_config).to(device)
    draft_model.initialize_from_target(target_model)

    optimizer = AdamW((p for p in draft_model.parameters() if p.requires_grad), lr=args.lr)
    loss_config = MiniDSparkLossConfig()
    texts = load_texts(args.texts)

    for step in range(1, args.steps + 1):
        start = ((step - 1) * args.batch_size) % len(texts)
        batch_texts = [texts[(start + i) % len(texts)] for i in range(args.batch_size)]
        batch = tokenize_text_batch(
            tokenizer,
            batch_texts,
            max_length=args.max_length,
            device=device,
        )
        cache = build_online_target_cache(
            target_model,
            batch["input_ids"],
            attention_mask=batch["attention_mask"],
            target_layer_ids=target_layer_ids,
        )
        outputs = draft_model(
            input_ids=batch["input_ids"],
            loss_mask=batch["loss_mask"],
            target_hidden_states=cache["target_hidden_states"],
            target_last_hidden_states=cache["target_last_hidden_states"],
        )
        loss, stats = compute_mini_dspark_loss(outputs, loss_config)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        print(
            f"step={step:04d} loss={stats['loss']:.4f} ce={stats['ce']:.4f} "
            f"l1={stats['l1']:.4f} conf={stats['confidence']:.4f} "
            f"accept_proxy={stats.get('accept_rate_proxy', 0.0):.4f}",
            flush=True,
        )

    torch.save(
        {
            "config": draft_config,
            "state_dict": draft_model.state_dict(),
            "target": args.target,
            "target_layer_ids": target_layer_ids,
        },
        args.output,
    )
    print(f"saved {args.output}")


if __name__ == "__main__":
    main()
