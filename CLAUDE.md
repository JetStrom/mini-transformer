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
5. Self-attention
6. Transformer block
7. Full model assembly
8. Training loop
9. Text generation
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

## Conventions
- All model code in `model.py`, all training/generation in `train.py`
- Use clear variable names (e.g., `block_size`, `n_embd`, `n_head`)
- Add brief inline comments for non-obvious lines
- Commit after each step so we can roll back or restart any step
- **Update CLAUDE.md at the end of each step** with any new info (completed steps, new files, config values, decisions made) so the next conversation has full context
