"""Step 4: Training data preparation — train/val split, batching, GPU placement.

This script will grow through Steps 4, 8 (training loop), and 9 (text generation).
For now it sets up everything needed to feed data into a transformer model.
"""

import torch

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

# ---- Section 6: Demo — pull a batch and inspect it ----
xb, yb = get_batch('train')

print("\n" + "=" * 60)
print("SECTION 6: DEMO BATCH")
print("=" * 60)
print(f"xb shape: {xb.shape}   dtype: {xb.dtype}   device: {xb.device}")
print(f"yb shape: {yb.shape}   dtype: {yb.dtype}   device: {yb.device}")

# Decode the first sequence to visually confirm the 1-character shift
first_x = decode(xb[0].cpu().tolist())
first_y = decode(yb[0].cpu().tolist())
print(f"\nFirst sequence in batch (truncated to 80 chars):")
print(f"  x: '{first_x[:80]}...'")
print(f"  y: '{first_y[:80]}...'")
print(f"\nNotice y is x shifted by one character — that's the prediction target!")
