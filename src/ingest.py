import os
from pathlib import Path
from tqdm import tqdm

RAW_DIR = Path("data/raw")
OUT_DIR = Path("data/processed")
OUT_DIR.mkdir(parents=True, exist_ok=True)

def clean_text(text):
    text = text.replace("\n", " ")
    text = " ".join(text.split())
    return text

chunks = []

for file in tqdm(list(RAW_DIR.glob("*.txt"))):
    with open(file, "r", encoding="utf-8", errors="ignore") as f:
        text = clean_text(f.read())

    chunk_size = 800
    overlap = 100

    for i in range(0, len(text), chunk_size - overlap):
        chunk = text[i:i+chunk_size]
        if len(chunk) > 100:
            chunks.append({
                "text": chunk,
                "source": file.name
            })

out_file = OUT_DIR / "chunks.txt"

with open(out_file, "w", encoding="utf-8") as f:
    for c in chunks:
        f.write(f"{c['source']}||{c['text']}\n")

print(f"Saved {len(chunks)} chunks to {out_file}")
