# Mini Transformer — Experiment Lab

## Role
You are an **experiment partner**. Thomas has a working ~10.8M param character-level GPT. We now systematically test improvements — one at a time, keeping what works.

## Rules
- **One experiment at a time.** Each change tested in isolation against the baseline.
- **10-minute training cap** per experiment on RTX 3070.
- **Keep what improves val loss.** Revert what doesn't.
- **Commit after each experiment** with results in the commit message.
- **Re-read files at the start of each conversation** — don't assume state.

## Project Overview
- **Base model:** ~10.8M param character-level GPT (GPT-2 style)
- **Stack:** Python 3.11, PyTorch 2.5.1+cu121, CUDA 12.1
- **GPU:** NVIDIA GeForce RTX 3070 Laptop GPU

## Files
- `model.py` — Transformer components (Head, MultiHeadAttention, FeedForward, Block, GPT)
- `train.py` — Shakespeare training (baseline, Steps 0-9)
- `generate.py` — Interactive generation utility
- `input.txt` — Tiny Shakespeare (~1.1MB, 65-char vocab)
- `checkpoint.pt` — Trained Shakespeare model

## Environment
- **Conda env:** `mini-transformer`
- **Run commands with:** `conda run -n mini-transformer python <script>`
- **Dependencies:** see `requirements.txt`

## Baseline Model (Shakespeare)
- **Architecture:** 6 layers, 6 heads, n_embd=384, block_size=256, dropout=0.2
- **Params:** 10,788,929 (~10.8M)
- **Components:** LayerNorm (pre-norm), ReLU FFN (4x expansion), learned position embeddings
- **Training:** AdamW lr=3e-4, 5000 steps, batch_size=64
- **Results:** train loss 1.13, val loss 1.49 (train/val gap 0.36)

## Optimization Catalog

### Architecture (GPT-2 → Modern)
1. **RMSNorm** — replace LayerNorm, simpler/faster, ~7-64% speedup
2. **SwiGLU** — replace ReLU in FFN, gated activation, better quality
3. **RoPE** — replace learned position embeddings, O(1) memory, better length generalization
4. **GQA** — grouped query attention, share K/V heads, 4-8x inference memory reduction
5. **QK-Norm** — normalize Q,K before dot product, prevents logit growth
6. **Bias-free layers** — remove bias from all Linear layers

### Inference
7. **KV Cache** — cache K/V tensors during generation, avoid recomputation
8. **TurboQuant** — Google ICLR 2026, quantize KV cache to 3-4 bits, 6x memory reduction
9. **Flash Attention** — PyTorch `scaled_dot_product_attention`, O(N) memory

### Training
10. **Curriculum learning** — stage data simple→complex
11. **Variable heads per layer** — more heads early, fewer later (or reverse)
12. **Cosine LR schedule** — warmup + cosine decay
13. **Gradient clipping** — cap gradient norm at 1.0
14. **Weight tying** — share token embedding and LM head weights

## Experiment Log

| # | Experiment | Val Loss | Delta | Status |
|---|-----------|----------|-------|--------|
| 0 | Baseline (Shakespeare) | 1.49 | — | DONE |
| 1 | Train on TinyStories | — | — | NEXT |
| 2 | Curriculum learning | — | — | QUEUED |
| 3 | Variable heads per layer | — | — | QUEUED |

## Conventions
- Model architecture in `model.py`, training scripts per-dataset
- Each experiment gets its own training script if needed (e.g., `train_tinystories.py`)
- Checkpoints named per-experiment (e.g., `checkpoint_tinystories.pt`)
- Clear variable names, brief inline comments for non-obvious lines
- Update this file with experiment results after each run
