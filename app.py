"""
Ollama RAG Assistant — Streamlit App
Privacy-first, fully local, multi-document Q&A with hybrid retrieval.
"""

import sys
import logging
from pathlib import Path

import streamlit as st

# ── Path Setup ──────────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

from config.settings import (
    OLLAMA_BASE_URL, DEFAULT_LLM_MODEL, DEFAULT_EMBED_MODEL,
    CHROMA_PERSIST_DIR, COLLECTION_NAME,
    CHUNK_SIZE, CHUNK_OVERLAP, CHUNK_MIN_SIZE,
    TOP_K_RETRIEVAL, HYBRID_ALPHA, USE_RERANKING, RERANK_TOP_N,
    TEMPERATURE, MAX_TOKENS, SYSTEM_PROMPT,
    APP_TITLE, APP_ICON, SUPPORTED_FORMATS,
)
from src.document_processor import DocumentProcessor
from src.vector_store import VectorStoreManager
from src.rag_chain import RAGChain

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ── Page Config ─────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title=APP_TITLE,
    page_icon=APP_ICON,
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ───────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* Sidebar */
[data-testid="stSidebar"] {background: #0f1117;}
[data-testid="stSidebar"] * {color: #e2e8f0 !important;}

/* Chat messages */
.chat-user   {background: #1e293b; border-left: 3px solid #6366f1; padding: 12px 16px; border-radius: 6px; margin: 6px 0;}
.chat-assistant {background: #0f1117; border-left: 3px solid #10b981; padding: 12px 16px; border-radius: 6px; margin: 6px 0;}

/* Source cards */
.source-card {background: #1e293b; border: 1px solid #334155; border-radius: 8px; padding: 10px 14px; margin: 4px 0; font-size: 0.85rem;}
.source-score {color: #10b981; font-weight: 600;}

/* Upload zone */
[data-testid="stFileUploader"] {border: 2px dashed #334155 !important; border-radius: 10px !important;}

/* Metric cards */
div[data-testid="metric-container"] {background: #1e293b; padding: 12px; border-radius: 8px; border: 1px solid #334155;}

/* Status badges */
.badge-ok  {background:#064e3b; color:#6ee7b7; padding:2px 8px; border-radius:99px; font-size:0.78rem;}
.badge-err {background:#7f1d1d; color:#fca5a5; padding:2px 8px; border-radius:99px; font-size:0.78rem;}

/* Hide Streamlit chrome */
#MainMenu, footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)


# ── Session State Bootstrap ──────────────────────────────────────────────────────
def init_state():
    defaults = {
        "messages": [],
        "vector_store": None,
        "rag_chain": None,
        "indexed_docs": [],
        "llm_model": DEFAULT_LLM_MODEL,
        "embed_model": DEFAULT_EMBED_MODEL,
        "alpha": HYBRID_ALPHA,
        "top_k": TOP_K_RETRIEVAL,
        "use_reranking": USE_RERANKING,
        "temperature": TEMPERATURE,
        "filter_docs": [],
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val

init_state()


# ── Core Component Initialisation ────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def get_vector_store(embed_model: str):
    vs = VectorStoreManager(
        persist_dir=CHROMA_PERSIST_DIR,
        collection_name=COLLECTION_NAME,
        embed_model=embed_model,
        ollama_base_url=OLLAMA_BASE_URL,
    )
    vs.load_or_create()
    return vs


def get_rag_chain(vs):
    return RAGChain(
        vector_store=vs,
        llm_model=st.session_state.llm_model,
        ollama_base_url=OLLAMA_BASE_URL,
        top_k=st.session_state.top_k,
        rerank_top_n=RERANK_TOP_N,
        alpha=st.session_state.alpha,
        use_reranking=st.session_state.use_reranking,
        temperature=st.session_state.temperature,
        max_tokens=MAX_TOKENS,
        system_prompt=SYSTEM_PROMPT,
    )


# ── Ollama Health Check ──────────────────────────────────────────────────────────
@st.cache_data(ttl=30)
def check_ollama() -> tuple[bool, list[str]]:
    try:
        import requests
        r = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=3)
        if r.status_code == 200:
            models = [m["name"] for m in r.json().get("models", [])]
            return True, models
    except Exception:
        pass
    return False, []


# ══════════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    # Header
    st.markdown(f"## {APP_ICON} {APP_TITLE}")
    st.caption("100% local · zero telemetry · privacy-first")
    st.divider()

    # Ollama status
    ollama_ok, available_models = check_ollama()
    if ollama_ok:
        st.markdown('<span class="badge-ok">● Ollama connected</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="badge-err">✕ Ollama offline</span>', unsafe_allow_html=True)
        st.error("Start Ollama: `ollama serve`")

    st.divider()

    # ── Model Selection ─────────────────────────────────────────────────────────
    st.markdown("### 🤖 Models")

    llm_options = available_models if available_models else [DEFAULT_LLM_MODEL]
    selected_llm = st.selectbox(
        "LLM Model",
        options=llm_options,
        index=llm_options.index(st.session_state.llm_model)
            if st.session_state.llm_model in llm_options else 0,
        help="The model used to generate answers",
    )
    st.session_state.llm_model = selected_llm

    embed_options = [m for m in available_models if "embed" in m.lower()] or [DEFAULT_EMBED_MODEL]
    selected_embed = st.selectbox(
        "Embedding Model",
        options=embed_options,
        index=embed_options.index(st.session_state.embed_model)
            if st.session_state.embed_model in embed_options else 0,
        help="Model used to embed document chunks",
    )
    st.session_state.embed_model = selected_embed

    st.divider()

    # ── Document Upload ─────────────────────────────────────────────────────────
    st.markdown("### 📄 Upload Documents")
    uploaded_files = st.file_uploader(
        f"Supports: {', '.join(f'.{e}' for e in SUPPORTED_FORMATS)}",
        type=SUPPORTED_FORMATS,
        accept_multiple_files=True,
        label_visibility="collapsed",
    )

    if uploaded_files:
        if st.button("⚡ Index Documents", type="primary", use_container_width=True):
            vs = get_vector_store(st.session_state.embed_model)
            processor = DocumentProcessor(
                chunk_size=CHUNK_SIZE,
                chunk_overlap=CHUNK_OVERLAP,
                min_chunk_size=CHUNK_MIN_SIZE,
            )
            total_added = 0
            progress = st.progress(0)
            status = st.empty()

            for i, file in enumerate(uploaded_files):
                status.text(f"Processing {file.name}…")
                try:
                    raw_chunks = processor.process_uploaded_bytes(file.read(), file.name)
                    lc_docs = [c.to_langchain_doc() for c in raw_chunks]
                    added = vs.add_documents(lc_docs)
                    total_added += added
                    if file.name not in st.session_state.indexed_docs:
                        st.session_state.indexed_docs.append(file.name)
                except Exception as e:
                    st.error(f"Failed to process {file.name}: {e}")
                progress.progress((i + 1) / len(uploaded_files))

            status.empty()
            progress.empty()
            st.success(f"✅ Indexed {total_added} new chunks from {len(uploaded_files)} file(s)")
            st.rerun()

    st.divider()

    # ── Indexed Documents ────────────────────────────────────────────────────────
    vs = get_vector_store(st.session_state.embed_model)
    stats = vs.get_stats()
    doc_list = stats.get("documents", [])

    if doc_list:
        st.markdown("### 📚 Knowledge Base")
        col1, col2 = st.columns(2)
        col1.metric("Documents", len(doc_list))
        col2.metric("Chunks", stats["total_chunks"])

        st.markdown("**Filter by document:**")
        all_names = [d["name"] for d in doc_list]
        selected_docs = st.multiselect(
            "Select documents to query",
            options=all_names,
            default=[],
            placeholder="All documents",
            label_visibility="collapsed",
        )
        st.session_state.filter_docs = selected_docs if selected_docs else []

        with st.expander("📋 Document details"):
            for d in doc_list:
                col_a, col_b, col_c = st.columns([3, 1, 1])
                col_a.markdown(f"📄 `{d['name']}`")
                col_b.markdown(f"_{d['chunks']} chunks_")
                if col_c.button("🗑️", key=f"del_{d['name']}", help=f"Remove {d['name']}"):
                    vs.delete_document(d["name"])
                    st.rerun()

    st.divider()

    # ── Retrieval Settings ───────────────────────────────────────────────────────
    with st.expander("⚙️ Retrieval Settings"):
        st.session_state.top_k = st.slider(
            "Top-K chunks", 2, 12, st.session_state.top_k,
            help="Number of chunks retrieved per query"
        )
        st.session_state.alpha = st.slider(
            "Hybrid alpha (Vector ↔ BM25)", 0.0, 1.0, st.session_state.alpha, 0.05,
            help="1.0 = pure vector, 0.0 = pure keyword (BM25)"
        )
        st.session_state.use_reranking = st.toggle(
            "Cross-encoder re-ranking", st.session_state.use_reranking,
            help="Re-ranks retrieved chunks for better precision"
        )
        st.session_state.temperature = st.slider(
            "Temperature", 0.0, 1.0, st.session_state.temperature, 0.05,
            help="Lower = more factual, higher = more creative"
        )

    if st.button("🧹 Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    if st.button("💣 Wipe Knowledge Base", use_container_width=True):
        vs.clear_all()
        st.session_state.indexed_docs = []
        st.session_state.messages = []
        st.rerun()


# ══════════════════════════════════════════════════════════════════════════════════
# MAIN CHAT AREA
# ══════════════════════════════════════════════════════════════════════════════════
st.markdown(f"## {APP_ICON} {APP_TITLE}")

# Status row
col1, col2, col3, col4 = st.columns(4)
col1.metric("Model", st.session_state.llm_model.split(":")[0])
col2.metric("Documents", len(doc_list))
col3.metric("Chunks", stats["total_chunks"])
filter_label = f"{len(st.session_state.filter_docs)} selected" if st.session_state.filter_docs else "All"
col4.metric("Active Filter", filter_label)

st.divider()

# Welcome message
if not st.session_state.messages:
    if not doc_list:
        st.info("👆 Upload documents in the sidebar to get started.")
    else:
        st.info(f"✅ {len(doc_list)} document(s) ready. Ask any question below.")

# ── Chat History ─────────────────────────────────────────────────────────────────
for msg in st.session_state.messages:
    role = msg["role"]
    content = msg["content"]

    if role == "user":
        st.markdown(f'<div class="chat-user">👤 <strong>You</strong><br>{content}</div>', unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="chat-assistant">🧠 <strong>Assistant</strong><br>{content}</div>', unsafe_allow_html=True)

        # Show sources
        if msg.get("sources"):
            with st.expander(f"📎 Sources ({len(msg['sources'])} chunks used)", expanded=False):
                for i, src in enumerate(msg["sources"], 1):
                    page_str = f" · Page {src['page_number']}" if src.get("page_number") else ""
                    st.markdown(
                        f'<div class="source-card">'
                        f'<strong>[{i}] {src["doc_name"]}</strong>{page_str} '
                        f'<span class="source-score">score: {src["relevance_score"]}</span>'
                        f'<br><small>{src["excerpt"]}</small>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )


# ── Chat Input ───────────────────────────────────────────────────────────────────
question = st.chat_input(
    "Ask a question about your documents…",
    disabled=not ollama_ok or not doc_list,
)

if question:
    # Append user message
    st.session_state.messages.append({"role": "user", "content": question})
    st.markdown(f'<div class="chat-user">👤 <strong>You</strong><br>{question}</div>', unsafe_allow_html=True)

    # Stream answer
    vs = get_vector_store(st.session_state.embed_model)
    chain = get_rag_chain(vs)

    answer_container = st.empty()
    full_answer = ""
    sources = []

    with st.spinner("🔍 Retrieving & generating…"):
        for token in chain.stream_query(
            question=question,
            filter_docs=st.session_state.filter_docs or None,
            chat_history=[
                {"role": m["role"], "content": m["content"]}
                for m in st.session_state.messages[:-1]
            ],
        ):
            if isinstance(token, dict):
                sources = token.get("sources", [])
            else:
                full_answer += token
                answer_container.markdown(
                    f'<div class="chat-assistant">🧠 <strong>Assistant</strong><br>{full_answer}▌</div>',
                    unsafe_allow_html=True,
                )

    # Final render (no cursor)
    answer_container.markdown(
        f'<div class="chat-assistant">🧠 <strong>Assistant</strong><br>{full_answer}</div>',
        unsafe_allow_html=True,
    )

    # Show sources inline
    if sources:
        with st.expander(f"📎 Sources ({len(sources)} chunks used)", expanded=True):
            for i, src in enumerate(sources, 1):
                page_str = f" · Page {src['page_number']}" if src.get("page_number") else ""
                st.markdown(
                    f'<div class="source-card">'
                    f'<strong>[{i}] {src["doc_name"]}</strong>{page_str} '
                    f'<span class="source-score">score: {src["relevance_score"]}</span>'
                    f'<br><small>{src["excerpt"]}</small>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

    # Save to history
    st.session_state.messages.append({
        "role": "assistant",
        "content": full_answer,
        "sources": sources,
    })
