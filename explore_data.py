"""Step 2: Explore the Tiny Shakespeare dataset."""

# Read the entire file into a string
with open('input.txt', 'r', encoding='utf-8') as f:
    text = f.read()

# --- 1. Preview the text ---
print("=" * 60)
print("FIRST 500 CHARACTERS OF THE DATASET")
print("=" * 60)
print(text[:500])
print("...")

# --- 2. Dataset size ---
print("\n" + "=" * 60)
print("DATASET SIZE")
print("=" * 60)
print(f"Total characters: {len(text):,}")
print(f"Total lines:      {len(text.splitlines()):,}")

# --- 3. Vocabulary (all unique characters) ---
chars = sorted(set(text))
vocab_size = len(chars)

print("\n" + "=" * 60)
print("VOCABULARY (all unique characters)")
print("=" * 60)
print(f"Number of unique characters (vocab_size): {vocab_size}")
print(f"Characters: {chars}")

# --- 4. Show each character clearly ---
print("\n" + "=" * 60)
print("CHARACTER LIST (with readable names for whitespace)")
print("=" * 60)
for i, ch in enumerate(chars):
    # Make whitespace characters visible
    if ch == '\n':
        display = '\\n (newline)'
    elif ch == ' ':
        display = '   (space)'
    elif ch == '\t':
        display = '\\t (tab)'
    else:
        display = ch
    print(f"  {i:2d}: {display}")
