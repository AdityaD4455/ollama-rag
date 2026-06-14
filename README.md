# 🧠 Ollama RAG Assistant

A fully **local**, **privacy-first** document Q&A system. No cloud APIs. No data leaves your machine.

Built with **LangChain · Ollama · ChromaDB · Streamlit**.

---

## ✨ Features

| Feature | Details |
|---|---|
| **Multi-document support** | Upload and query across many PDFs, TXTs, MDs, DOCXs at once |
| **Hybrid retrieval** | Dense vector search + BM25 keyword search, fused via Reciprocal Rank Fusion |
| **Cross-encoder re-ranking** | Re-ranks retrieved chunks with a cross-encoder for higher precision |
| **Streaming answers** | Token-by-token streaming directly from Ollama |
| **Source citations** | Every answer shows which document and page it came from |
| **Document filtering** | Query only specific documents from your knowledge base |
| **Persistent storage** | ChromaDB persists between sessions — no re-indexing needed |
| **Any Ollama model** | Works with llama3.2, mistral, gemma2, phi3, etc. |
| **100% local** | Zero telemetry, zero cloud, zero API keys |

---

## 🚀 Quick Start

### 1. Install Ollama
```bash
# macOS / Linux
curl -fsSL https://ollama.com/install.sh | sh

# Windows: download from https://ollama.com/download
```

### 2. Start Ollama & pull models
```bash
ollama serve   # Keep this running in a terminal

# In a new terminal:
ollama pull llama3.2          # LLM for generation
ollama pull nomic-embed-text  # Embeddings
```

### 3. Clone & setup
```bash
cd ollama-rag
chmod +x setup.sh && ./setup.sh
```

Or manually:
```bash
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 4. Launch
```bash
streamlit run app.py
# Open http://localhost:8501
```

---

## 📁 Project Structure

```
ollama-rag/
├── app.py                    # Streamlit UI
├── requirements.txt
├── setup.sh                  # One-shot setup script
├── config/
│   └── settings.py           # All tunable parameters
├── src/
│   ├── document_processor.py # PDF/TXT/MD/DOCX parsing & chunking
│   ├── vector_store.py       # ChromaDB + hybrid search + re-ranking
│   └── rag_chain.py          # LangChain + Ollama streaming pipeline
└── data/
    ├── uploads/              # (optional) local file storage
    └── chroma_db/            # Persistent vector database
```

---

## ⚙️ Configuration

Edit `config/settings.py` to tune everything:

```python
# Model defaults
DEFAULT_LLM_MODEL    = "llama3.2"
DEFAULT_EMBED_MODEL  = "nomic-embed-text"

# Chunking
CHUNK_SIZE    = 1000   # characters per chunk
CHUNK_OVERLAP = 200    # overlap between chunks

# Retrieval
TOP_K_RETRIEVAL = 6    # chunks retrieved
HYBRID_ALPHA    = 0.5  # 0=BM25 only, 1=vector only
USE_RERANKING   = True

# Generation
TEMPERATURE = 0.1      # low for factual answers
MAX_TOKENS  = 2048
```

---

## 🔍 How Retrieval Works

```
Query
  │
  ├─► Dense Vector Search (Ollama embeddings → ChromaDB cosine similarity)
  │
  ├─► BM25 Keyword Search (in-memory sparse index)
  │
  ├─► Reciprocal Rank Fusion (combines both ranked lists)
  │
  ├─► Cross-Encoder Re-ranking (optional, boosts precision)
  │
  └─► Top N chunks → Ollama LLM → Streamed answer + citations
```

---

## 🛠️ Troubleshooting

**Ollama not connecting?**
```bash
ollama serve   # Must be running
curl http://localhost:11434/api/tags   # Test
```

**Model not found?**
```bash
ollama list    # See installed models
ollama pull llama3.2   # Pull the default
```

**Slow indexing?**
- Reduce `CHUNK_SIZE` in settings.py
- Use a smaller embedding model (`mxbai-embed-large` is fast)

**Out of memory?**
- Use a smaller LLM (`llama3.2:3b`, `phi3:mini`)
- Reduce `TOP_K_RETRIEVAL`

---

## 📊 Recommended Models

| Use Case | LLM | Embedding |
|---|---|---|
| Best quality | `llama3.2` or `mistral` | `nomic-embed-text` |
| Fast / low RAM | `llama3.2:3b` or `phi3:mini` | `nomic-embed-text` |
| Multilingual | `gemma2` | `multilingual-e5-large` |
| Code-heavy docs | `codellama` | `nomic-embed-text` |

---

## 📄 Supported File Formats

- **PDF** — with page-level metadata
- **TXT / Markdown** — plain text
- **DOCX** — Microsoft Word documents

---

## 🔒 Privacy

- All processing runs on your local machine
- No data is sent to any external server
- ChromaDB stores embeddings locally in `data/chroma_db/`
- Completely offline after model download
