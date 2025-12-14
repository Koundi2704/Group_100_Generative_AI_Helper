import os
import streamlit as st
import faiss
import numpy as np
from dotenv import load_dotenv
from openai import OpenAI

# ------------------ CONFIG ------------------
load_dotenv()
client = OpenAI()

FAISS_INDEX = "data/processed/faiss.index"
META_FILE = "data/processed/meta.txt"
CHUNKS_FILE = "data/processed/chunks.txt"

TOP_K = 5

# ------------------ PAGE SETUP ------------------
st.set_page_config(
    page_title="Generative AI Helper",
    page_icon="📚",
    layout="wide"
)

# ------------------ STYLES ------------------
st.markdown("""
<style>
body {
    background-color: #0f1117;
}
.main {
    background-color: #0f1117;
}
h1, h2, h3 {
    color: #ffffff;
}
.stTextInput > div > div > input {
    background-color: #1c1f26;
    color: white;
}
.stButton button {
    background-color: #2563eb;
    color: white;
    border-radius: 8px;
}
.stButton button:hover {
    background-color: #1e40af;
}
.sidebar-content {
    background-color: #111827;
}
</style>
""", unsafe_allow_html=True)

# ------------------ LOAD DATA ------------------
@st.cache_resource
def load_faiss():
    index = faiss.read_index(FAISS_INDEX)
    with open(META_FILE, "r", encoding="utf-8") as f:
        sources = [line.strip() for line in f.readlines()]
    return index, sources

@st.cache_data
def load_chunks():
    chunks = []
    with open(CHUNKS_FILE, "r", encoding="utf-8") as f:
        for line in f:
            if "||" in line:
                _, text = line.split("||", 1)
                chunks.append(text.strip())
    return chunks

index, sources = load_faiss()
chunks = load_chunks()

# ------------------ SIDEBAR ------------------
with st.sidebar:
    st.markdown("## 📚 Generative AI Helper")
    st.markdown(
        "Ask questions about **Generative AI** using a **custom knowledge base** built with:"
    )
    st.markdown("""
- 🔹 OpenAI Embeddings  
- 🔹 FAISS Vector Search  
- 🔹 Streamlit UI  
""")

    st.divider()

    st.markdown("### 📊 Dataset Stats")
    st.metric("Total Chunks", len(chunks))
    st.metric("Unique Sources", len(set(sources)))
    st.metric("Vector Dimensions", index.d)

    st.divider()
    st.markdown("Built by **Koundinya 🚀**")

# ------------------ MAIN UI ------------------
st.markdown("# 📘 Generative AI Helper")
st.markdown(
    "Ask questions about **Generative AI concepts** using your own dataset. "
    "Answers are **grounded in retrieved documents** — no hallucinations."
)

query = st.text_input(
    "💬 Enter your question",
    placeholder="e.g. What is Generative AI?"
)

# ------------------ QUERY FLOW ------------------
if query:
    with st.spinner("🔍 Retrieving relevant context..."):
        query_embedding = client.embeddings.create(
            model="text-embedding-3-small",
            input=query
        ).data[0].embedding

        query_vector = np.array([query_embedding]).astype("float32")
        distances, indices = index.search(query_vector, TOP_K)

        retrieved_chunks = [chunks[i] for i in indices[0]]
        retrieved_sources = [sources[i] for i in indices[0]]

        context = "\n\n".join(retrieved_chunks)

    prompt = f"""
You are a helpful AI assistant.
Answer the question strictly using the context below.
If the answer is not in the context, say "I don't know."

Context:
{context}

Question:
{query}
"""

    with st.spinner("🧠 Generating answer..."):
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}]
        )

        answer = response.choices[0].message.content

    # ------------------ OUTPUT ------------------
    st.subheader("✅ Answer")
    st.write(answer)

    with st.expander("📄 View Retrieved Context"):
        for i, chunk in enumerate(retrieved_chunks):
            st.markdown(f"**Chunk {i + 1}**")
            st.write(chunk)
            st.divider()

    st.subheader("🔗 Sources")
    for src in sorted(set(retrieved_sources)):
        st.markdown(f"- `{src}`")

else:
    st.info("👉 Enter a question above to get started.")
