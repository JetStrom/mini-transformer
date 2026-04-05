"""Interactive generation utility — load checkpoint and play with different settings."""
import torch
from model import GPT

# ---- Tokenizer ----
with open('input.txt', 'r', encoding='utf-8') as f:
    text = f.read()
chars = sorted(list(set(text)))
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}
encode = lambda s: [stoi[c] for c in s]
decode = lambda l: ''.join([itos[i] for i in l])

# ---- Load model from checkpoint ----
device = 'cuda' if torch.cuda.is_available() else 'cpu'
model = GPT(vocab_size=65, n_embd=384, n_head=6, n_layer=6, block_size=256, dropout=0.2).to(device)
checkpoint = torch.load('checkpoint.pt', map_location=device, weights_only=True)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()
print(f"Loaded checkpoint from step {checkpoint['step']} on {device}")

# ---- Interactive loop ----
print("\nShakespeare Generator")
print("=" * 40)
print("Commands:")
print("  Just press Enter for defaults")
print("  Type 'quit' to exit\n")

while True:
    # Get prompt
    prompt_str = input("Prompt (default: newline): ").strip()
    if prompt_str.lower() == 'quit':
        break

    # Get temperature
    temp_str = input("Temperature (default: 0.8): ").strip()
    if temp_str.lower() == 'quit':
        break
    temperature = float(temp_str) if temp_str else 0.8

    # Get top_k
    topk_str = input("Top-k (default: 10, 0=off): ").strip()
    if topk_str.lower() == 'quit':
        break
    top_k = int(topk_str) if topk_str else 10
    if top_k == 0:
        top_k = None

    # Get length
    len_str = input("Length (default: 500): ").strip()
    if len_str.lower() == 'quit':
        break
    max_tokens = int(len_str) if len_str else 500

    # Generate
    if prompt_str:
        idx = torch.tensor([encode(prompt_str)], dtype=torch.long, device=device)
    else:
        idx = torch.zeros((1, 1), dtype=torch.long, device=device)

    print("\n" + "-" * 40)
    tokens = model.generate(idx, max_new_tokens=max_tokens, temperature=temperature, top_k=top_k)
    print(decode(tokens[0].tolist()))
    print("-" * 40 + "\n")
