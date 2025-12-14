# 🤖 Generative AI Helper
INFO7390.17738.202610 — Advanced Data Science Engineering & Methods

A Retrieval-Augmented Generation (RAG) application that allows users to ask
questions about Generative AI using a custom knowledge base. Answers are grounded
in retrieved documents using vector similarity search — no hallucinations.

---

## 🔧 Tech Stack

- Embedding Model: text-embedding-3-small
- Vector Database: FAISS (L2 similarity)
- LLM: GPT-4o-mini
- Backend: Python
- UI: Streamlit
- Environment Management: python-dotenv

---

## 📁 Project Structure

Group_100_Generative_AI_Helper/
|
├── data/
│   ├── raw/                  # Original text documents
│   └── processed/
│       ├── chunks.txt        # Chunked text data
│       ├── faiss.index       # FAISS vector index
│       └── meta.txt          # Source metadata
|
├── src/
│   ├── ingest.py             # Chunking + preprocessing
│   ├── embed.py              # Embedding generation + FAISS indexing
│   ├── retrieve.py           # Vector search + retrieval logic
│   └── app.py                # Streamlit UI
|
├── .env                      # OpenAI API key (not committed)
└── README.md

---

## 📊 Dataset Statistics

- Total documents: Multiple Generative AI reference files
- Total chunks: ~500
- Chunk size: ~800 characters
- Overlap: ~100 characters
- Embedding dimension: 1536
- Vector index type: FAISS IndexFlatL2

---

## ⚙️ Setup Instructions

1. Create and activate a virtual environment (optional but recommended)

2. Install dependencies:
   pip install openai faiss-cpu python-dotenv streamlit numpy

3. Create a `.env` file in the project root:
   OPENAI_API_KEY=your_api_key_here

---

## 🚀 Running the Pipeline

Step 1 — Chunk raw documents:
   python3 src/ingest.py

Step 2 — Generate embeddings and build FAISS index:
   python3 src/embed.py

Step 3 — (Optional) Test retrieval in terminal:
   python3 src/retrieve.py

Step 4 — Launch the Streamlit app:
   python3 -m streamlit run src/app.py

The app will be available at:
   http://localhost:8501

---

## 🧠 How It Works

1. Raw documents are split into overlapping text chunks
2. Each chunk is converted into embeddings using OpenAI
3. Embeddings are stored in a FAISS vector index
4. User queries are embedded and matched against the index
5. Relevant chunks are retrieved and passed to the LLM
6. The LLM generates grounded answers using retrieved context

---

## 🎨 UI Features

- Premium dark theme
- Sidebar branding and project info
- Dataset statistics display
- Expandable retrieved context
- Source attribution for every answer

---

## ⚠️ Limitations

- Answer quality depends on the coverage and quality of the source documents.
- FAISS IndexFlatL2 performs exact search and may not scale efficiently to very large datasets.
- The system does not perform re-ranking or citation scoring beyond vector similarity.


## 📌 Notes

- The `.env` file is excluded from version control
- FAISS index is generated locally
- All answers are grounded in retrieved documents
- Designed for educational and portfolio use

---

## 👤 Author

Built by Koundinya  
INFO7390 — Advanced Data Science Engineering & Methods  
Northeastern University
