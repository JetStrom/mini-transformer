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

### Continual Learning (the big problem)
**Core dilemma:** Full retraining is too expensive at scale. Naive fine-tuning causes catastrophic forgetting (new knowledge overwrites old). The brain solves this — we want to find out how.

**Approaches to test (mostly novel/underexplored):**

15. **Vertical growth + partial retraining** — add new layer(s), train them + X% of existing layers. How much old network do we need to unfreeze? What's the minimum?
16. **Where to insert new capacity** — add fine-tuning layers early, middle, or end of the network? Does position matter? (Literature mostly assumes end; early/middle is underexplored)
17. **FFN-only fine-tuning** — freeze all attention matrices, only train FFN layers. Research shows FFN holds factual knowledge; attention holds structural patterns. Can we update facts without breaking grammar?
18. **Attention-only fine-tuning** — the reverse: freeze FFN, only retrain attention. Does this teach new patterns while preserving knowledge?
19. **Dynamic head surgery** — add or remove attention heads for new tasks. Can heads specialize per domain?
20. **Loss-guided selective unfreezing** — run new data through frozen model, identify layers/neurons with highest loss contribution, unfreeze only those. "Train only where it doesn't fit."
21. **Intentional forgetting / pruning-first** — before learning new things, prune low-importance weights to make room. The brain is better at forgetting the right things than remembering — can we replicate this? Related: CLNP (Continual Learning via Neural Pruning).
22. **Elastic Weight Consolidation (EWC)** — add penalty term to loss that protects weights important to old tasks (measured by Fisher information). Well-studied but worth benchmarking.
23. **Experience replay** — mix small % of old training data into new training batches. Simple but effective baseline.
24. **Progressive LoRA-style adapters** — add small trainable matrices alongside frozen layers (low-rank adaptation). Each new dataset gets its own tiny adapter.
25. **Nested/modular learning** — train independent sub-networks within the model, one per domain. Route inputs to the right sub-network. (Google's "Nested Learning" 2025)
26. **Distillation-based retention** — before fine-tuning, use old model as teacher: add KL-divergence loss between old and new model outputs on old data, preventing drift.
27. **Gradient surgery** — when gradients for new task conflict with old task knowledge, project them to be orthogonal. Prevents interference at the optimization level.
28. **Horizontal growth + partial retraining** — widen layers (add neurons/embedding dims) instead of stacking new layers. Train new capacity + X% of old. Research (LiGO, 2023) shows learning a linear mapping from small→large model can accelerate training vs. random init. Less explored for continual learning than vertical growth.

### Learned Memory & Prediction (rethinking the fixed context window)
29. **Trained selective cache** — instead of forcing a fixed window of 256 chars, train the model to *learn* what to remember and what to discard. Related: NAMMs (Neural Attention Memory Models, ICLR 2025) evolve memory controllers per-layer; Titans use surprise-driven retention (high prediction error = worth remembering); HMT (Hierarchical Memory Transformer) learns segment summaries as compressed memory. Our angle: can a small 10M model learn its own retention policy?
30. **Multi-token forward prediction** — instead of predicting only the next token, predict N tokens ahead simultaneously. Meta (2024) showed multiple output heads sharing one transformer trunk gives 3x faster inference + better long-horizon reasoning. Recent work adds "register tokens" interleaved in input for scalability. For us: does predicting 2-4 chars ahead improve character-level modeling? Does it help the model plan words instead of guessing char-by-char?
31. **Non-adjacent prediction** — variant of #30 where output heads predict non-sequential future tokens (e.g., token+1, token+3, token+7). Forces the model to learn structure at multiple scales simultaneously.

## Evaluation Framework

Every experiment is scored on the same metrics. Claude runs all evaluations and records results.

### Automated KPIs
- **Val loss** — primary metric, lower is better
- **Train loss** — for measuring overfitting gap (train - val)
- **Perplexity** — `exp(val_loss)`, interpretable as "how many chars the model is confused between"
- **Training time** — wall clock seconds for full run
- **Params** — total parameter count (changes if architecture changes)
- **Tokens/sec** — training throughput

### Fixed Test Cases (Claude evaluates each manually)
All generated with `temperature=0.8, top_k=10, max_new_tokens=200`. Same settings every time.

| # | Prompt | Tests for |
|---|--------|-----------|
| T1 | `"Once upon a time"` | Basic story coherence, sentence structure |
| T2 | `"The cat sat on the"` | Simple word completion, common sense |
| T3 | `"Why did the"` | Question formation, grammar |
| T4 | `"She walked into the room and"` | Narrative continuation, action sequencing |
| T5 | `""` (empty / newline start) | Unprompted generation, what the model defaults to |

Each test case scored 1-5 by Claude on:
- **Spelling** — are words spelled correctly? (char-level models struggle here)
- **Grammar** — proper sentence structure?
- **Coherence** — does it make sense for 3+ words in a row?
- **Creativity** — surprising or interesting content vs. repetitive loops?

### Claude's Subjective "Feel" Score
After reading all 5 test outputs, Claude gives one overall score:
- **1** — Gibberish, random characters
- **2** — Occasional real words but mostly nonsense
- **3** — Recognizable sentences, frequent errors, some repetition
- **4** — Reads like broken but understandable English, clear structure
- **5** — Reads fluently, could pass as (simple) human writing

### Evaluation Record Template
```
## Experiment N: [name]
KPIs: val_loss=X.XX | train_loss=X.XX | perplexity=X.XX | time=Xs | params=X | tok/s=X

T1 "Once upon a time": [first 80 chars of output]
   Spelling: X/5 | Grammar: X/5 | Coherence: X/5 | Creativity: X/5

T2 "The cat sat on the": [first 80 chars of output]
   Spelling: X/5 | Grammar: X/5 | Coherence: X/5 | Creativity: X/5

T3 "Why did the": [first 80 chars of output]
   Spelling: X/5 | Grammar: X/5 | Coherence: X/5 | Creativity: X/5

T4 "She walked into the room and": [first 80 chars of output]
   Spelling: X/5 | Grammar: X/5 | Coherence: X/5 | Creativity: X/5

T5 "" (empty): [first 80 chars of output]
   Spelling: X/5 | Grammar: X/5 | Coherence: X/5 | Creativity: X/5

FEEL: X/5 — [one sentence justification]
```

## Experiment Log

| # | Experiment | Val Loss | Perplexity | Feel | Status |
|---|-----------|----------|------------|------|--------|
| 0 | Baseline (Shakespeare) | 1.49 | 4.44 | —/5 | DONE |
| 1 | Train on TinyStories | — | — | —/5 | NEXT |
| 2 | Curriculum learning | — | — | —/5 | QUEUED |
| 3 | Variable heads per layer | — | — | —/5 | QUEUED |

## Conventions
- Model architecture in `model.py`, training scripts per-dataset
- Each experiment gets its own training script if needed (e.g., `train_tinystories.py`)
- Checkpoints named per-experiment (e.g., `checkpoint_tinystories.pt`)
- Clear variable names, brief inline comments for non-obvious lines
- Update this file with experiment results after each run
