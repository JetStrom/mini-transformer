"""Step 6: Transformer block — FeedForward, Block (with residual + LayerNorm).

All model components live in this file. train.py handles data and training.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

# ---- Hyperparameters (duplicated from train.py for standalone testing) ----
n_embd = 384
n_head = 6
n_layer = 6          # number of transformer blocks stacked
head_size = n_embd // n_head  # 64
dropout = 0.2
block_size = 256
vocab_size = 65      # number of unique characters in Tiny Shakespeare


class Head(nn.Module):
    """One head of self-attention."""

    def __init__(self, n_embd, head_size, block_size, dropout):
        super().__init__()
        # Three projections: n_embd -> head_size each (no bias, following the original paper)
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

    def __init__(self, n_embd, num_heads, head_size, block_size, dropout):
        super().__init__()
        # Create num_heads independent Head instances
        # nn.ModuleList (not a plain Python list!) so PyTorch can find their weights
        self.heads = nn.ModuleList([Head(n_embd, head_size, block_size, dropout) for _ in range(num_heads)])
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


class FeedForward(nn.Module):
    """A simple position-wise feed-forward network.

    Each position gets its own mini MLP: expand to 4x, apply ReLU, project back.
    This lets each token independently "think about" what attention gathered.
    """

    def __init__(self, n_embd, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),   # expand: 384 -> 1536
            nn.ReLU(),                         # nonlinearity
            nn.Linear(4 * n_embd, n_embd),    # project back: 1536 -> 384
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)  # (B, T, 384) -> (B, T, 384)


class Block(nn.Module):
    """Transformer block: communication (attention) followed by computation (FFN).

    Uses pre-norm (LayerNorm before each sub-layer) and residual connections.
    Input and output are both (B, T, n_embd), so blocks can be stacked.
    """

    def __init__(self, n_embd, n_head, block_size, dropout):
        super().__init__()
        head_size = n_embd // n_head
        self.sa = MultiHeadAttention(n_embd, n_head, head_size, block_size, dropout)
        self.ffwd = FeedForward(n_embd, dropout)
        self.ln1 = nn.LayerNorm(n_embd)  # norm before attention
        self.ln2 = nn.LayerNorm(n_embd)  # norm before feed-forward

    def forward(self, x):
        x = x + self.sa(self.ln1(x))     # residual + attention (communicate)
        x = x + self.ffwd(self.ln2(x))   # residual + feed-forward (think)
        return x


class GPT(nn.Module):
    """Full GPT language model: embeddings + transformer blocks + output head.

    Takes token IDs in, produces next-token predictions out.
    """

    def __init__(self, vocab_size, n_embd, n_head, n_layer, block_size, dropout):
        super().__init__()
        self.block_size = block_size

        # Token embedding: lookup table mapping each token ID to a vector
        # e.g., character 'a' (ID 39) -> a learned 384-dim vector
        self.token_embedding = nn.Embedding(vocab_size, n_embd)

        # Position embedding: lookup table mapping each position to a vector
        # Position 0 gets one vector, position 1 gets another, etc.
        # This tells the model WHERE each token sits in the sequence
        self.position_embedding = nn.Embedding(block_size, n_embd)

        # Stack of transformer blocks: the core of the model
        # Each block refines the representations through attention + feed-forward
        self.blocks = nn.Sequential(
            *[Block(n_embd, n_head, block_size, dropout) for _ in range(n_layer)]
        )

        # Final layer norm (one last normalization before predicting)
        self.ln_f = nn.LayerNorm(n_embd)

        # Language model head: project from embedding space to vocab predictions
        # 384-dim vector -> 65 scores (one per possible next character)
        self.lm_head = nn.Linear(n_embd, vocab_size)

    def forward(self, idx, targets=None):
        """
        Args:
            idx: token IDs, shape (B, T) where B=batch, T=sequence length
            targets: target token IDs for loss computation, shape (B, T)
                     Pass None during generation (we only need logits)
        Returns:
            logits: next-token scores, shape (B, T, vocab_size)
            loss: cross-entropy loss (scalar), or None if targets not provided
        """
        B, T = idx.shape

        # Step 1: Look up token embeddings — what each token IS
        tok_emb = self.token_embedding(idx)          # (B, T) -> (B, T, n_embd)

        # Step 2: Look up position embeddings — where each token SITS
        # torch.arange(T) = [0, 1, 2, ..., T-1]
        # device=idx.device ensures this tensor is on the same device (GPU) as idx
        pos_emb = self.position_embedding(torch.arange(T, device=idx.device))  # (T, n_embd)

        # Step 3: Combine — add token identity + position info
        # pos_emb broadcasts: (T, n_embd) + (B, T, n_embd) works because
        # PyTorch adds a batch dimension automatically
        x = tok_emb + pos_emb                        # (B, T, n_embd)

        # Step 4: Pass through all transformer blocks
        x = self.blocks(x)                           # (B, T, n_embd)

        # Step 5: Final layer norm
        x = self.ln_f(x)                             # (B, T, n_embd)

        # Step 6: Project to vocabulary — get a score for each possible next token
        logits = self.lm_head(x)                     # (B, T, vocab_size)

        # Step 7: Compute loss if we have targets (training mode)
        if targets is None:
            loss = None
        else:
            # F.cross_entropy expects (N, C) logits and (N,) targets
            # We have (B, T, C) and (B, T), so flatten them
            B, T, C = logits.shape
            logits_flat = logits.view(B * T, C)      # (B*T, vocab_size)
            targets_flat = targets.view(B * T)       # (B*T,)
            loss = F.cross_entropy(logits_flat, targets_flat)

        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        """Generate new tokens autoregressively.

        Args:
            idx: starting context, shape (B, T) — the tokens we've seen so far
            max_new_tokens: how many new tokens to generate
            temperature: controls randomness (0 = greedy, 1 = standard, <1 = sharper)
            top_k: if set, only sample from the top k most likely tokens
        Returns:
            idx extended to shape (B, T + max_new_tokens)
        """
        for _ in range(max_new_tokens):
            # Crop context to the last block_size tokens
            # Why? Our position embeddings only go up to block_size (256).
            # If we've generated more than that, we can only "look back" 256 chars.
            idx_cond = idx[:, -self.block_size:]

            # Forward pass — get predictions for every position
            logits, _ = self(idx_cond)     # (B, T, vocab_size)

            # We only care about the LAST position's prediction
            # (that's the prediction for what comes next)
            logits = logits[:, -1, :]      # (B, vocab_size)

            if temperature == 0:
                # Greedy: always pick the highest-scoring token
                # Deterministic — same input always gives same output
                idx_next = logits.argmax(dim=-1, keepdim=True)  # (B, 1)
            else:
                # Scale logits by temperature before softmax
                # temperature < 1 → sharper distribution (more confident picks)
                # temperature > 1 → flatter distribution (more random picks)
                logits = logits / temperature

                # Optional top-k: zero out everything except the k most likely tokens
                if top_k is not None:
                    # Find the score of the k-th highest token
                    top_values, _ = torch.topk(logits, top_k, dim=-1)
                    # Set everything below that threshold to -inf
                    # After softmax, -inf becomes 0 probability
                    logits[logits < top_values[:, [-1]]] = float('-inf')

                # Convert scores to probabilities
                probs = F.softmax(logits, dim=-1)          # (B, vocab_size)

                # Sample one token from the distribution
                # This is where the randomness comes in!
                idx_next = torch.multinomial(probs, num_samples=1)  # (B, 1)

            # Append the new token to our sequence and repeat
            idx = torch.cat([idx, idx_next], dim=1)        # (B, T+1)

        return idx


# ---- Quick tests (run with: python model.py) ----
if __name__ == '__main__':
    torch.manual_seed(1337)

    # Test Head: fake input of 4 sequences, 8 tokens, 384-dim embeddings
    x = torch.randn(4, 8, 384)
    head = Head(n_embd, head_size, block_size, dropout)
    head.eval()  # turn off dropout so output is deterministic
    out = head(x)
    print("=== Head test ===")
    print(f"Input shape:  {x.shape}")      # expect (4, 8, 384)
    print(f"Output shape: {out.shape}")     # expect (4, 8, 64)
    print(f"Correct: {out.shape == (4, 8, 64)}")

    # Test MultiHeadAttention: 6 heads, each with head_size=64
    mha = MultiHeadAttention(n_embd, n_head, head_size, block_size, dropout)
    mha.eval()
    out = mha(x)
    print("\n=== MultiHeadAttention test ===")
    print(f"Input shape:  {x.shape}")      # expect (4, 8, 384)
    print(f"Output shape: {out.shape}")     # expect (4, 8, 384)
    print(f"Correct: {out.shape == (4, 8, 384)}")
    # Count trainable parameters
    params = sum(p.numel() for p in mha.parameters())
    print(f"Parameters: {params:,}")

    # Test FeedForward: expand 384 -> 1536 -> 384
    ffn = FeedForward(n_embd, dropout)
    ffn.eval()
    out = ffn(x)
    print("\n=== FeedForward test ===")
    print(f"Input shape:  {x.shape}")      # expect (4, 8, 384)
    print(f"Output shape: {out.shape}")     # expect (4, 8, 384)
    print(f"Correct: {out.shape == (4, 8, 384)}")
    params = sum(p.numel() for p in ffn.parameters())
    print(f"Parameters: {params:,}")

    # Test Block: one full transformer layer
    block = Block(n_embd, n_head, block_size, dropout)
    block.eval()
    out = block(x)
    print("\n=== Block test ===")
    print(f"Input shape:  {x.shape}")      # expect (4, 8, 384)
    print(f"Output shape: {out.shape}")     # expect (4, 8, 384)
    print(f"Correct: {out.shape == (4, 8, 384)}")
    params = sum(p.numel() for p in block.parameters())
    print(f"Parameters: {params:,}")

    # Test GPT: the full model!
    import math
    model = GPT(vocab_size, n_embd, n_head, n_layer, block_size, dropout)
    model.eval()
    # Feed it fake token IDs (integers 0-64) instead of float embeddings
    idx = torch.randint(0, vocab_size, (4, 8))        # (B=4, T=8)
    targets = torch.randint(0, vocab_size, (4, 8))    # same shape for loss
    logits, loss = model(idx, targets)
    print("\n=== GPT test ===")
    print(f"Input shape:    {idx.shape}")              # (4, 8)
    print(f"Logits shape:   {logits.shape}")           # expect (4, 8, 65)
    print(f"Correct shape:  {logits.shape == (4, 8, vocab_size)}")
    print(f"Loss:           {loss.item():.4f}")        # expect ~4.17
    expected_loss = -math.log(1 / vocab_size)
    print(f"Expected loss:  {expected_loss:.4f} (-ln(1/{vocab_size}))")
    print(f"Loss is close:  {abs(loss.item() - expected_loss) < 0.5}")
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total params:   {total_params:,}")
