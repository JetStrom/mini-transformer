"""Step 5: Self-attention — Head and MultiHeadAttention.

All model components live in this file. train.py handles data and training.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

# ---- Hyperparameters (duplicated from train.py) ----
# These will be consolidated into the GPT class in Step 7.
# For now we duplicate them here to avoid circular imports.
n_embd = 384
n_head = 6
head_size = n_embd // n_head  # 64
dropout = 0.2
block_size = 256


class Head(nn.Module):
    """One head of self-attention."""

    def __init__(self, head_size):
        super().__init__()
        # Three projections: 384 -> 64 each (no bias, following the original paper)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.key   = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        # Causal mask: lower-triangular matrix so position t can't see t+1, t+2, ...
        # register_buffer = store this tensor on the same device as the model,
        # but don't treat it as a trainable parameter
        self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape  # batch, time (sequence length), channels (embedding dim)

        q = self.query(x)   # (B, T, C) @ (C, head_size) -> (B, T, head_size)
        k = self.key(x)     # (B, T, C) @ (C, head_size) -> (B, T, head_size)
        v = self.value(x)   # (B, T, C) @ (C, head_size) -> (B, T, head_size)

        # Attention scores: how much does each position care about each other position?
        # q @ k^T: (B, T, head_size) @ (B, head_size, T) -> (B, T, T)
        wei = q @ k.transpose(-2, -1) * (k.shape[-1] ** -0.5)

        # Causal mask: fill future positions with -inf so softmax gives them 0
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))

        # Softmax: turn scores into probabilities (each row sums to 1)
        wei = F.softmax(wei, dim=-1)  # (B, T, T)

        # Dropout: randomly zero out 20% of attention weights during training
        wei = self.dropout(wei)

        # Weighted sum of values
        out = wei @ v  # (B, T, T) @ (B, T, head_size) -> (B, T, head_size)
        return out


class MultiHeadAttention(nn.Module):
    """Multiple heads of self-attention running in parallel."""

    def __init__(self, num_heads, head_size):
        super().__init__()
        # Create num_heads independent Head instances
        # nn.ModuleList (not a plain Python list!) so PyTorch can find their weights
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        # Projection: mix findings from all heads back together
        self.proj = nn.Linear(n_embd, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # Run all heads in parallel, concatenate their outputs on the last dimension
        # Each head returns (B, T, head_size=64), concat 6 of them -> (B, T, 384)
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        # Project and dropout: (B, T, 384) -> (B, T, 384)
        out = self.dropout(self.proj(out))
        return out


# ---- Quick tests (run with: python model.py) ----
if __name__ == '__main__':
    torch.manual_seed(1337)

    # Test Head: fake input of 4 sequences, 8 tokens, 384-dim embeddings
    x = torch.randn(4, 8, 384)
    head = Head(head_size)
    head.eval()  # turn off dropout so output is deterministic
    out = head(x)
    print("=== Head test ===")
    print(f"Input shape:  {x.shape}")      # expect (4, 8, 384)
    print(f"Output shape: {out.shape}")     # expect (4, 8, 64)
    print(f"Correct: {out.shape == (4, 8, 64)}")

    # Test MultiHeadAttention: 6 heads, each with head_size=64
    mha = MultiHeadAttention(num_heads=n_head, head_size=head_size)
    mha.eval()
    out = mha(x)
    print("\n=== MultiHeadAttention test ===")
    print(f"Input shape:  {x.shape}")      # expect (4, 8, 384)
    print(f"Output shape: {out.shape}")     # expect (4, 8, 384)
    print(f"Correct: {out.shape == (4, 8, 384)}")
    # Count trainable parameters
    params = sum(p.numel() for p in mha.parameters())
    print(f"Parameters: {params:,}")
