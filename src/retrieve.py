import faiss
import numpy as np
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()
client = OpenAI()

INDEX_FILE = "data/processed/faiss.index"
META_FILE = "data/processed/meta.txt"

# Load FAISS index
index = faiss.read_index(INDEX_FILE)

# Load metadata
with open(META_FILE, "r", encoding="utf-8") as f:
    sources = [line.strip() for line in f.readlines()]

def retrieve(query, top_k=5):
    # Create query embedding
    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=query
    )
    query_vector = np.array(response.data[0].embedding).astype("float32").reshape(1, -1)

    # Search FAISS
    distances, indices = index.search(query_vector, top_k)

    results = []
    for idx in indices[0]:
        results.append(sources[idx])

    return results

if __name__ == "__main__":
    q = input("Ask a question: ")
    results = retrieve(q)
    print("\nRelevant sources:")
    for r in results:
        print("-", r)
