# mini-DSpark

This is a compact DSpark implementation for reading and small experiments. It
keeps the core path from the full repo and drops the production machinery:

```text
target model hidden states -> anchor/block draft model -> CE/L1/confidence loss
target model verify loop -> speculative decoding acceptance metrics
```

What is intentionally omitted:

- distributed training, FSDP, checkpoint manager, tensorboard logging;
- the 38 TB offline target-cache protocol;
- Qwen/Gemma-specific RoPE and attention implementations;
- Markov head variants.

## Files

- `model.py`: minimal block draft model. Each sampled anchor produces
  `block_size` draft positions. Draft queries attend to target context before
  the anchor and to their own block of mask/anchor embeddings.
- `loss.py`: CE, optional L1 distribution matching, and optional confidence
  head loss.
- `data.py`: online target hidden-state cache from a frozen Hugging Face
  `AutoModelForCausalLM`.
- `spec_decode.py`: readable speculative decoding loop with rejection sampling.
- `train_tiny.py`: small smoke-training script.

## Smoke Train

Use a tiny HF model first:

```bash
python -m mini_dspark.train_tiny \
  --target sshleifer/tiny-gpt2 \
  --steps 20 \
  --block-size 4 \
  --num-anchors 8
```

For a local Qwen-style target, pass the local path and layer ids:

```bash
python -m mini_dspark.train_tiny \
  --target /path/to/Qwen3 \
  --target-layer-ids 1,9,17,25,33 \
  --steps 20
```

## Shape Map

Training forward:

```text
input_ids              [B, T]
target_hidden_states   [B, T, len(target_layer_ids) * H]
draft_logits           [B, num_anchors, block_size, V]
target_ids             [B, num_anchors, block_size]
eval_mask              [B, num_anchors, block_size]
```

The full DeepSpec DSpark model is still the source of truth for serious runs;
this mini version is meant to make the algorithm path small enough to modify in
one sitting.
