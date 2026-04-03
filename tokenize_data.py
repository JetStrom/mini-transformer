"""Step 3: Character-level tokenization of the Shakespeare dataset."""

import torch

# ---- Section 1: Read the dataset ----
with open('input.txt', 'r', encoding='utf-8') as f:
    text = f.read()

print("=" * 60)
print("SECTION 1: DATASET LOADED")
print("=" * 60)
print(f"Total characters: {len(text):,}")

# ---- Section 2: Build vocabulary and lookup tables ----
chars = sorted(set(text))       # all unique characters, in order
vocab_size = len(chars)

# Two dictionaries: one to go from character -> integer, one to go back
stoi = {ch: i for i, ch in enumerate(chars)}  # string to integer
itos = {i: ch for i, ch in enumerate(chars)}  # integer to string

print("\n" + "=" * 60)
print("SECTION 2: VOCABULARY & LOOKUP TABLES")
print("=" * 60)
print(f"Vocab size: {vocab_size}")
print(f"\nExample mappings (stoi):")
for ch in [' ', 'a', 'z', 'A', 'Z', '!', '.', '\n']:
    display = repr(ch) if ch in ('\n', ' ') else ch
    print(f"  {display:8s} -> {stoi[ch]}")
print(f"\nReverse mappings (itos):")
for i in [0, 1, 39, 52, 64]:
    ch = itos[i]
    display = repr(ch) if ch in ('\n', ' ') else ch
    print(f"  {i:2d} -> {display}")

# ---- Section 3: Encode and decode functions ----
def encode(s):
    """Convert a string into a list of integers."""
    return [stoi[c] for c in s]

def decode(l):
    """Convert a list of integers back into a string."""
    return ''.join([itos[i] for i in l])

print("\n" + "=" * 60)
print("SECTION 3: ENCODE & DECODE FUNCTIONS")
print("=" * 60)
print("encode(string) -> list of integers   (one per character)")
print("decode(list)   -> string             (joined back together)")
print(f"\nQuick peek:  encode('Hi') = {encode('Hi')}")
print(f"             decode([20, 47]) = '{decode([20, 47])}'")

# ---- Section 4: Round-trip demonstration ----
print("\n" + "=" * 60)
print("SECTION 4: ROUND-TRIP TEST")
print("=" * 60)

# Test 1: a simple string
test1 = "Hello!"
encoded1 = encode(test1)
decoded1 = decode(encoded1)
print(f"Original:  '{test1}'")
print(f"Encoded:   {encoded1}")
print(f"Decoded:   '{decoded1}'")
print(f"Match:     {test1 == decoded1}")

# Test 2: first 50 characters of Shakespeare
test2 = text[:50]
encoded2 = encode(test2)
decoded2 = decode(encoded2)
print(f"\nOriginal:  '{test2}'")
print(f"Encoded:   {encoded2}")
print(f"Decoded:   '{decoded2}'")
print(f"Match:     {test2 == decoded2}")

# ---- Section 5: Encode the full dataset into a tensor ----
data = torch.tensor(encode(text), dtype=torch.long)

print("\n" + "=" * 60)
print("SECTION 5: FULL DATASET AS A TENSOR")
print("=" * 60)
print(f"Shape: {data.shape}")
print(f"Dtype: {data.dtype}")
print(f"\nFirst 100 values:\n{data[:100]}")
print(f"\nThose 100 values decoded:\n'{decode(data[:100].tolist())}'")


