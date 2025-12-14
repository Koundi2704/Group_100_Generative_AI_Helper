import os
from dotenv import load_dotenv
import faiss
import numpy as np
from openai import OpenAI

print("embed.py started")

# Load environment variables
load_dotenv()

# OpenAI client
client = OpenAI()

# File paths
CHUNKS_FILE = "data/processed/chunks.txt"
INDEX_FILE = "data/processed/faiss.index"
META_FILE = "data/processed/meta.txt"

texts = []
sources = []

# Read chunks
with open(CHUNKS_FILE, "r", encoding="utf-8") as f:
    for line in f:
        if "||" not in line:
            continue
        source, text = line.split("||", 1)
        texts.append(text.strip())
        sources.append(source.strip())

print(f"Loaded {len(texts)} text chunks")

# Generate embeddings
embeddings = []

for i, text in enumerate(texts):
    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=text
    )
    embeddings.append(response.data[0].embedding)

    if (i + 1) % 50 == 0:
        print(f"Embedded {i + 1}/{len(texts)} chunks")

# Convert to NumPy
embedding_matrix = np.array(embeddings).astype("float32")

# Build FAISS index
dimension = embedding_matrix.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(embedding_matrix)

# Save index
faiss.write_index(index, INDEX_FILE)

# Save metadata
with open(META_FILE, "w", encoding="utf-8") as f:
    for src in sources:
        f.write(src + "\n")

print("✅ FAISS index created")
print(f"Saved index to {INDEX_FILE}")
print(f"Saved metadata to {META_FILE}")
