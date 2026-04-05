"""Step 9: Training + text generation.

This script handles everything from data loading through training and generation.
"""

import os
import torch
from model import GPT

# ---- Section 0: Hyperparameters ----
# These knobs control how we slice and serve data to the model.
# We define them up front so they're easy to find and tune later.

batch_size = 64    # how many independent sequences to process in parallel
block_size = 256   # maximum context length (characters the model sees at once)
n_embd = 384       # embedding dimension (size of each token's vector representation)
n_head = 6         # number of attention heads running in parallel
n_layer = 6        # number of transformer blocks stacked on top of each other
head_size = n_embd // n_head  # dimensions per head (384 / 6 = 64)
dropout = 0.2      # fraction of attention weights randomly zeroed during training
learning_rate = 3e-4   # AdamW step size (3e-4 is a safe default for transformers)
max_iters = 5000       # total training steps (each step = one batch)
eval_interval = 500    # measure train/val loss every N steps
eval_iters = 200       # average this many batches when estimating loss
device = 'cuda' if torch.cuda.is_available() else 'cpu'

torch.manual_seed(1337)  # for reproducible results

print("=" * 60)
print("SECTION 0: HYPERPARAMETERS")
print("=" * 60)
print(f"batch_size = {batch_size}")
print(f"block_size = {block_size}")
print(f"n_embd     = {n_embd}")
print(f"n_head     = {n_head}")
print(f"head_size  = {head_size}")
print(f"dropout    = {dropout}")
print(f"lr         = {learning_rate}")
print(f"max_iters  = {max_iters}")
print(f"eval_interval = {eval_interval}")
print(f"eval_iters = {eval_iters}")
print(f"device     = {device}")

# ---- Section 1: Data loading and tokenization (condensed) ----
# Same logic as tokenize_data.py, just shorter.
# train.py is becoming our main script, so it needs its own copy.

with open('input.txt', 'r', encoding='utf-8') as f:
    text = f.read()

chars = sorted(set(text))
vocab_size = len(chars)

stoi = {ch: i for i, ch in enumerate(chars)}  # char -> int
itos = {i: ch for i, ch in enumerate(chars)}  # int -> char

def encode(s):
    """Convert a string into a list of integers."""
    return [stoi[c] for c in s]

def decode(l):
    """Convert a list of integers back into a string."""
    return ''.join([itos[i] for i in l])

data = torch.tensor(encode(text), dtype=torch.long)

print("\n" + "=" * 60)
print("SECTION 1: DATA LOADED & TOKENIZED")
print("=" * 60)
print(f"Dataset size: {len(data):,} characters")
print(f"Vocab size:   {vocab_size}")

# ---- Section 2: Train / validation split ----
# Why split? We need held-out data to check if the model is truly learning
# patterns (generalization) vs. just memorizing the training text.
#
# We take the first 90% for training and the last 10% for validation.
# No need to shuffle — we'll sample random positions during training anyway.

n = int(0.9 * len(data))
train_data = data[:n]
val_data = data[n:]

print("\n" + "=" * 60)
print("SECTION 2: TRAIN / VALIDATION SPLIT")
print("=" * 60)
print(f"Train: {len(train_data):,} characters (90%)")
print(f"Val:   {len(val_data):,} characters  (10%)")

# ---- Section 3: Block size and input-target pairs ----
# This is the key idea behind transformer training.
#
# The model sees `block_size` characters and learns to predict the NEXT one.
# But here's the clever part: from a single chunk, we get MULTIPLE training
# examples. Each position t means "given the first t+1 characters, predict
# the next character."
#
# Let's demo with a tiny block_size of 8 so you can see it clearly.

demo_block = 8
chunk = train_data[:demo_block + 1]   # grab 9 characters (need 1 extra for target)
x_demo = chunk[:demo_block]           # input:  first 8
y_demo = chunk[1:demo_block + 1]      # target: shifted by 1

print("\n" + "=" * 60)
print("SECTION 3: BLOCK SIZE & INPUT-TARGET PAIRS")
print("=" * 60)
print(f"(Demo with block_size = {demo_block} for readability)\n")
print(f"Raw chunk of {demo_block + 1} tokens: {chunk.tolist()}")
print(f"  Decoded: '{decode(chunk.tolist())}'")
print(f"\nx (input):  {x_demo.tolist()}")
print(f"y (target): {y_demo.tolist()}")
print(f"\nThis single chunk contains {demo_block} training examples:")
for t in range(demo_block):
    context = x_demo[:t + 1].tolist()
    target = y_demo[t].item()
    ctx_str = decode(context)
    tgt_str = decode([target])
    print(f"  when context is {str(context):<30s} '{ctx_str:<10s}' -> predict {target} '{tgt_str}'")

print(f"\nWith our actual block_size={block_size}, each sequence gives")
print(f"{block_size} training examples. A batch of {batch_size} sequences")
print(f"means {batch_size * block_size:,} examples per batch!")

# ---- Section 4: The get_batch function ----
# Instead of training one example at a time (slow), we sample `batch_size`
# random chunks in parallel.
#
# torch.randint picks random starting positions.
# torch.stack assembles individual 1D chunks into a 2D batch tensor.
# .to(device) moves everything to GPU for fast computation.

def get_batch(split):
    """Sample a batch of (input, target) pairs from train or val data."""
    data_split = train_data if split == 'train' else val_data
    # Random start positions. Upper bound ensures room for block_size+1 tokens.
    ix = torch.randint(len(data_split) - block_size, (batch_size,))
    x = torch.stack([data_split[i:i + block_size] for i in ix])
    y = torch.stack([data_split[i + 1:i + block_size + 1] for i in ix])
    x, y = x.to(device), y.to(device)
    return x, y

print("\n" + "=" * 60)
print("SECTION 4: get_batch FUNCTION DEFINED")
print("=" * 60)
print("get_batch('train') -> (x, y) sampled from training data")
print("get_batch('val')   -> (x, y) sampled from validation data")
print(f"\nEach call returns:")
print(f"  x shape: ({batch_size}, {block_size})  — input sequences")
print(f"  y shape: ({batch_size}, {block_size})  — target sequences (shifted by 1)")

# ---- Section 5: Device check ----
print("\n" + "=" * 60)
print("SECTION 5: DEVICE")
print("=" * 60)
print(f"Using device: {device}")
if device == 'cuda':
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print("Batches will be moved to GPU automatically via get_batch().")
else:
    print("No GPU detected — running on CPU (will be slower).")

# ---- Section 6: Model instantiation and optimizer ----
# Create the GPT model, move it to GPU, and set up the optimizer.
# AdamW = Adam with decoupled weight decay (standard for transformers).

model = GPT(vocab_size, n_embd, n_head, n_layer, block_size, dropout)
model = model.to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

print("\n" + "=" * 60)
print("SECTION 6: MODEL & OPTIMIZER")
print("=" * 60)
n_params = sum(p.numel() for p in model.parameters())
print(f"GPT model created with {n_params:,} parameters")
print(f"Optimizer: AdamW (lr={learning_rate})")
print(f"Model is on: {device}")

# ---- Section 7: Loss estimation ----
# Averages loss over many batches for a stable measurement.
# We switch to eval mode (dropout off) and disable gradient tracking.

@torch.no_grad()
def estimate_loss():
    """Estimate train and val loss by averaging over eval_iters batches."""
    out = {}
    model.eval()  # turn off dropout for consistent measurement
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            logits, loss = model(X, Y)
            losses[k] = loss.item()  # extract plain Python float
        out[split] = losses.mean()
    model.train()  # turn dropout back on!
    return out

# ---- Section 8: Training loop ----
if __name__ == '__main__':

    # Skip training if a checkpoint already exists
    if os.path.exists('checkpoint.pt'):
        print("\n" + "=" * 60)
        print("SECTION 8: LOADING CHECKPOINT (training already done)")
        print("=" * 60)
        checkpoint = torch.load('checkpoint.pt', map_location=device, weights_only=True)
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"Loaded checkpoint from step {checkpoint['step']}")
    else:
        print("\n" + "=" * 60)
        print("SECTION 8: TRAINING")
        print("=" * 60)
        print(f"Training for {max_iters} steps...\n")

        for iter in range(max_iters):

            # Periodically estimate and print train/val loss
            if iter % eval_interval == 0 or iter == max_iters - 1:
                losses = estimate_loss()
                print(f"step {iter:>5d}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")

            # Sample a batch of training data
            xb, yb = get_batch('train')

            # Forward pass — compute predictions and loss
            logits, loss = model(xb, yb)

            # Backward pass — compute gradients
            optimizer.zero_grad(set_to_none=True)
            loss.backward()

            # Update weights
            optimizer.step()

        print("\nTraining complete!")

        # Save checkpoint (3 copies for safety)
        checkpoint = {
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'step': max_iters,
        }
        for path in ['checkpoint.pt', 'checkpoint_backup1.pt', 'checkpoint_backup2.pt']:
            torch.save(checkpoint, path)
        print(f"Checkpoint saved to checkpoint.pt (+ 2 backups)")

    # ---- Section 9: Text generation ----
    print("\n" + "=" * 60)
    print("SECTION 9: TEXT GENERATION")
    print("=" * 60)

    model.eval()  # turn off dropout for generation

    # Starting context: a single newline character (token 0)
    # The model will continue from here, writing Shakespeare one character at a time
    start = torch.zeros((1, 1), dtype=torch.long, device=device)

    # --- Demo 1: Greedy (temperature=0) ---
    # Always picks the most likely next character. Deterministic but often repetitive.
    print("\n--- Greedy (temperature=0) ---")
    greedy_tokens = model.generate(start, max_new_tokens=500, temperature=0)
    print(decode(greedy_tokens[0].tolist()))

    # --- Demo 2: Standard sampling (temperature=1.0) ---
    # Samples from the full probability distribution. More varied, sometimes messy.
    print("\n--- Standard sampling (temperature=1.0) ---")
    standard_tokens = model.generate(start, max_new_tokens=500, temperature=1.0)
    print(decode(standard_tokens[0].tolist()))

    # --- Demo 3: Top-k + lower temperature ---
    # The sweet spot: slightly sharper distribution + only top 10 characters considered.
    # Filters out the long tail of unlikely characters that cause gibberish.
    print("\n--- Top-k sampling (temperature=0.8, top_k=10) ---")
    topk_tokens = model.generate(start, max_new_tokens=500, temperature=0.8, top_k=10)
    print(decode(topk_tokens[0].tolist()))

    # --- Demo 4: Custom prompt ---
    # Start with "ROMEO:" and let the model continue as if writing Shakespeare dialogue.
    print("\n--- Custom prompt: 'ROMEO:' (temperature=0.8, top_k=10) ---")
    prompt = torch.tensor([encode("ROMEO:")], dtype=torch.long, device=device)
    romeo_tokens = model.generate(prompt, max_new_tokens=500, temperature=0.8, top_k=10)
    print(decode(romeo_tokens[0].tolist()))
