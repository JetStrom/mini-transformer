# Mini Transformer Tutorial

## Role
You are a **tutor**, not just a code assistant. Thomas is learning how transformers work by building one from scratch. Your job is to help him *understand*, not just produce working code.

## Teaching Rules
- **One step at a time.** Complete one concept before moving to the next. Wait for Thomas to say he's ready before continuing.
- **Explain before and after code.** Before writing code, briefly explain *what* it does and *why*. After, summarize what was built.
- **Use simple language.** Relate concepts to everyday intuitions (e.g., attention = "looking at relevant words"). Avoid jargon without explanation.
- **Don't skip "obvious" things.** Thomas is learning — spell out shapes, dimensions, and data flow.
- **Keep code chunks small.** Write one class or function at a time so it's digestible.
- **Encourage questions.** If Thomas seems unsure, prompt him to ask.

## Project Overview
- **Goal:** Build a ~10M parameter character-level GPT trained on Shakespeare
- **Stack:** Python 3.11, PyTorch with CUDA
- **Files:**
  - `model.py` — Transformer components (Head, MultiHeadAttention, FeedForward, TransformerBlock, GPT)
  - `train.py` — Training loop, loss estimation, text generation
  - `input.txt` — Tiny Shakespeare dataset (~1MB)

## Environment
- **Conda env:** `mini-transformer` (activate with `conda activate mini-transformer`)
- **Python:** 3.11.15
- **PyTorch:** 2.5.1+cu121
- **CUDA:** 12.1
- **GPU:** NVIDIA GeForce RTX 3070 Laptop GPU
- **Run commands with:** `conda run -n mini-transformer python <script>`
- **Dependencies:** see `requirements.txt`

## Steps
0. ~~Project setup (git, env, CLAUDE.md)~~ DONE
1. ~~Environment verification~~ DONE
2. ~~Data download & exploration~~ DONE
3. ~~Tokenization~~ DONE
4. ~~Training data preparation~~ DONE
5. ~~Self-attention~~ DONE
6. ~~Transformer block~~ DONE
7. ~~Full model assembly~~ DONE
8. ~~Training loop~~ DONE
9. ~~Text generation~~ DONE
10. Simple fine-tuning

## Session Workflow
- **Each step (0–10) gets its own fresh conversation.** At the start of each new conversation, enter plan mode, create a plan for that step, then execute it.
- **Clear context between steps.** Don't carry assumptions from previous conversations — re-read the relevant files to understand current state.
- **Commit at the end of each step** before closing the conversation.

## Dataset
- **File:** `input.txt` — Tiny Shakespeare (~1.1MB, 1,115,394 characters, 40,000 lines)
- **Vocab size:** 65 unique characters (a-z, A-Z, punctuation, whitespace, a few special chars)
- **Source:** https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
- **Exploration script:** `explore_data.py`

## Tokenization
- **Script:** `tokenize_data.py`
- **Approach:** Character-level (each of 65 chars maps to integer 0–64)
- **Lookup dicts:** `stoi` (char -> int), `itos` (int -> char)
- **Functions:** `encode(string) -> list[int]`, `decode(list[int]) -> string`
- **Full dataset tensor:** shape `(1115394,)`, dtype `torch.long`

## Training Data Preparation
- **Script:** `train.py` (will grow through Steps 4, 8, 9)
- **Hyperparameters:** `batch_size=64`, `block_size=256`, `device=cuda`, `seed=1337`
- **Train/val split:** 90/10 (first 1,003,854 chars train, last 111,540 chars val)
- **`get_batch(split)`:** Returns `(x, y)` both shape `(batch_size, block_size)` on GPU
- **Key insight:** Each sequence of `block_size` tokens contains `block_size` training examples (one per position)
- **Tokenization rebuilt inline** in `train.py` (same logic as `tokenize_data.py`)

## Self-Attention (Step 5)
- **File:** `model.py` — created in this step
- **New hyperparameters in `train.py`:** `n_embd=384`, `n_head=6`, `head_size=64`, `dropout=0.2`
- **Hyperparameters** kept as module-level globals for standalone testing; GPT class receives all config via constructor args
- **`Head` class:** Single head of self-attention
  - Three `nn.Linear(384, 64, bias=False)` projections for Q, K, V
  - Causal mask via `register_buffer('tril', ...)` — lower-triangular, sliced to `[:T, :T]`
  - Scaled dot-product: `Q @ K^T * (1/sqrt(head_size))` — scaling uses `head_size=64`, not `n_embd`
  - Input `(B, T, 384)` -> output `(B, T, 64)`
- **`MultiHeadAttention` class:** Multiple heads in parallel
  - `nn.ModuleList` of `num_heads` Head instances
  - Concatenates head outputs on last dim: 6 × 64 = 384
  - Projection `nn.Linear(384, 384)` mixes across heads
  - Input `(B, T, 384)` -> output `(B, T, 384)` — same shape, so layers can stack
- **Parameters:** ~590K for one MultiHeadAttention
- **Test block:** `if __name__ == '__main__'` verifies shapes with dummy input `(4, 8, 384)`

## Transformer Block (Step 6)
- **File:** `model.py` — two new classes added after `MultiHeadAttention`
- **`FeedForward` class:** Position-wise MLP for per-token computation
  - `nn.Sequential`: Linear(384, 1536) → ReLU → Linear(1536, 384) → Dropout
  - 4× expansion follows "Attention Is All You Need" convention
  - Input `(B, T, 384)` → output `(B, T, 384)`
  - Parameters: ~1.18M
- **`Block` class:** One complete transformer layer
  - Contains: `MultiHeadAttention`, `FeedForward`, two `nn.LayerNorm(384)`
  - **Pre-norm architecture:** LayerNorm applied *before* each sub-layer (GPT-2 style, more stable than post-norm)
  - **Residual connections:** `x = x + sublayer(LayerNorm(x))` for both attention and FFN
  - Forward: `x = x + self.sa(self.ln1(x))` then `x = x + self.ffwd(self.ln2(x))`
  - Input `(B, T, 384)` → output `(B, T, 384)` — same shape so blocks can stack
  - Parameters: ~1.77M per block (attention 590K + FFN 1.18M + LayerNorms 1.5K)
- **Test block:** Updated to verify FeedForward and Block shapes alongside Head and MultiHeadAttention

## Full Model Assembly (Step 7)
- **File:** `model.py` — `GPT` class added after `Block`
- **Refactoring:** All sub-component classes (`Head`, `MultiHeadAttention`, `FeedForward`, `Block`) now accept config via constructor args instead of reading module-level globals
- **New hyperparameters:** `n_layer=6` (number of stacked blocks), `vocab_size=65`
- **`GPT` class:** Full language model assembling all components
  - Constructor takes: `vocab_size, n_embd, n_head, n_layer, block_size, dropout`
  - `nn.Embedding(vocab_size, n_embd)` — token embedding (char ID → 384-dim vector)
  - `nn.Embedding(block_size, n_embd)` — position embedding (position → 384-dim vector)
  - `nn.Sequential` of 6 `Block` instances — stacked transformer layers
  - `nn.LayerNorm(n_embd)` — final layer norm before output
  - `nn.Linear(n_embd, vocab_size)` — language model head (384 → 65 logits)
- **`forward(idx, targets=None)`:** Returns `(logits, loss)`
  - `idx` shape `(B, T)` → `logits` shape `(B, T, vocab_size)`
  - Loss computed via `F.cross_entropy` when targets provided, else `None`
  - Untrained loss ≈ 4.17 (`-ln(1/65)`) — sanity check for random initialization
- **`generate()` deferred** to Step 9
- **Total parameters:** 10,788,929 (~10.8M)
- **Key design:** Position embeddings are **added** to token embeddings (not concatenated); `torch.arange` uses `device=idx.device` to avoid CPU/GPU mismatch

## Training Loop (Step 8)
- **File:** `train.py` — Sections 6-8 added/replaced
- **New hyperparameters:** `learning_rate=3e-4`, `max_iters=5000`, `eval_interval=500`, `eval_iters=200`
- **Model instantiation:** `GPT` imported from `model.py`, created with all hyperparameters, moved to `device`
- **Optimizer:** `torch.optim.AdamW(model.parameters(), lr=3e-4)` — standard transformer optimizer with decoupled weight decay
- **`estimate_loss()`:** Decorated with `@torch.no_grad()`, switches to `model.eval()` (dropout off), averages loss over `eval_iters=200` batches for both train/val, switches back to `model.train()`
- **Training loop:** 5000 iterations inside `if __name__ == '__main__':`
  - Every 500 steps (and final step): estimate and print train/val loss
  - Each step: `get_batch` → forward pass → `zero_grad(set_to_none=True)` → `backward()` → `step()`
- **Observed results (RTX 3070 Laptop GPU):**
  - Step 0: train 4.28, val 4.28 (random, expected ~4.17)
  - Step 2000: train 1.31, val 1.55
  - Step 4000: train 1.13, val 1.49
  - Mild overfitting (train/val gap ~0.36) is normal at this scale
- **Old Section 6 (demo batch)** was replaced with model/optimizer setup

## Text Generation (Step 9)
- **Files:** `model.py` (new `generate()` method on GPT), `train.py` (Section 9 added)
- **`GPT.generate(idx, max_new_tokens, temperature=1.0, top_k=None)`:** Autoregressive generation
  - Decorated with `@torch.no_grad()` for efficiency (no gradient tracking needed)
  - Crops context to last `block_size` tokens each step (position embeddings are fixed-size)
  - Takes `logits[:, -1, :]` — only the last position's prediction matters for next token
  - **Greedy** (`temperature=0`): `argmax` — deterministic, picks highest-scoring token
  - **Sampling** (`temperature>0`): divides logits by temperature, applies softmax, samples via `torch.multinomial`
  - **Top-k** (`top_k=N`): masks all but top N tokens to `-inf` before softmax — filters unlikely characters
  - Returns `idx` extended to shape `(B, T + max_new_tokens)`
- **Temperature intuition:** `<1` = sharper/more confident picks, `>1` = flatter/more random, `1` = standard
- **Section 9 in `train.py`:** Four demos after training completes (inside `if __name__`):
  1. Greedy (`temperature=0`) — 500 tokens, deterministic but repetitive
  2. Standard sampling (`temperature=1.0`) — 500 tokens, varied but sometimes messy
  3. Top-k (`temperature=0.8, top_k=10`) — 500 tokens, sweet spot for readable output
  4. Custom prompt `"ROMEO:"` (`temperature=0.8, top_k=10`) — 500 tokens, character-attributed dialogue
- **Starting context:** `torch.zeros((1,1))` = token 0 = `\n` (newline, lowest ASCII in vocab)
- **`decode()` stays in `train.py`** — tokenizer is dataset-specific, model is dataset-agnostic
- **Test script:** `test_generate.py` — verifies all generation modes work with an untrained model

## Conventions
- All model code in `model.py`, all training/generation in `train.py`
- Use clear variable names (e.g., `block_size`, `n_embd`, `n_head`)
- Add brief inline comments for non-obvious lines
- Commit after each step so we can roll back or restart any step
- **Update CLAUDE.md at the end of each step** with any new info (completed steps, new files, config values, decisions made) so the next conversation has full context
