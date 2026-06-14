"""
Configuration for the Ollama RAG System.
Edit these settings to match your local setup.
"""

# ─── Ollama Settings ───────────────────────────────────────────────────────────
OLLAMA_BASE_URL = "http://localhost:11434"
DEFAULT_LLM_MODEL = "llama3.2"          # Change to any model you have pulled
DEFAULT_EMBED_MODEL = "nomic-embed-text" # Best local embedding model

# ─── ChromaDB Settings ─────────────────────────────────────────────────────────
CHROMA_PERSIST_DIR = "./data/chroma_db"
COLLECTION_NAME = "rag_documents"

# ─── Chunking Strategy ─────────────────────────────────────────────────────────
CHUNK_SIZE = 1000           # Characters per chunk
CHUNK_OVERLAP = 200         # Overlap between chunks
CHUNK_MIN_SIZE = 100        # Discard chunks smaller than this

# ─── Retrieval Settings ────────────────────────────────────────────────────────
TOP_K_RETRIEVAL = 6         # Number of chunks to retrieve
HYBRID_ALPHA = 0.5          # 0.0 = BM25 only, 1.0 = vector only, 0.5 = balanced
USE_RERANKING = True        # Re-rank retrieved chunks by relevance
RERANK_TOP_N = 4            # Keep top N after reranking

# ─── Generation Settings ───────────────────────────────────────────────────────
MAX_TOKENS = 2048
TEMPERATURE = 0.1           # Low for factual Q&A
CONTEXT_WINDOW_TOKENS = 4096

# ─── UI Settings ───────────────────────────────────────────────────────────────
APP_TITLE = "Local RAG Assistant"
APP_ICON = "🧠"
MAX_UPLOAD_SIZE_MB = 50
SUPPORTED_FORMATS = ["pdf", "txt", "md", "docx"]

# ─── System Prompt ─────────────────────────────────────────────────────────────
SYSTEM_PROMPT = """You are an expert document analyst. Your job is to answer questions \
accurately based ONLY on the provided context from the user's documents.

Rules:
- Answer only from the provided context. Do not use outside knowledge.
- If the answer is not in the context, say "I couldn't find this in the uploaded documents."
- Cite which document or section your answer comes from when possible.
- Be concise, precise, and structured. Use bullet points for lists.
- If multiple documents disagree, note the discrepancy.
"""
