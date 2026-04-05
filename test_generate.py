"""Quick test: verify generate() works by importing the trained model."""
import torch
from model import GPT

# Rebuild tokenizer (same as train.py)
with open('input.txt', 'r', encoding='utf-8') as f:
    text = f.read()
chars = sorted(list(set(text)))
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}
encode = lambda s: [stoi[c] for c in s]
decode = lambda l: ''.join([itos[i] for i in l])

device = 'cuda' if torch.cuda.is_available() else 'cpu'

# Create model (untrained — just testing that generate() runs without errors)
model = GPT(vocab_size=65, n_embd=384, n_head=6, n_layer=6, block_size=256, dropout=0.2).to(device)
model.eval()

start = torch.zeros((1, 1), dtype=torch.long, device=device)

print('--- Greedy (temperature=0) ---')
greedy = model.generate(start, max_new_tokens=100, temperature=0)
print(decode(greedy[0].tolist()))

print('\n--- Standard sampling (temperature=1.0) ---')
standard = model.generate(start, max_new_tokens=100, temperature=1.0)
print(decode(standard[0].tolist()))

print('\n--- Top-k (temperature=0.8, top_k=10) ---')
topk = model.generate(start, max_new_tokens=100, temperature=0.8, top_k=10)
print(decode(topk[0].tolist()))

print('\n--- Custom prompt: ROMEO: (temperature=0.8, top_k=10) ---')
prompt = torch.tensor([encode('ROMEO:')], dtype=torch.long, device=device)
romeo = model.generate(prompt, max_new_tokens=100, temperature=0.8, top_k=10)
print(decode(romeo[0].tolist()))

print('\nAll generation modes work!')
