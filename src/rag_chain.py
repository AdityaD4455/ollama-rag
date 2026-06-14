"""
RAG Chain — Orchestrates retrieval + generation with Ollama.
Supports streaming, source citation, and multi-document filtering.
"""

import logging
from typing import List, Optional, Generator, Dict, Any, Tuple
from dataclasses import dataclass, field

from langchain_core.documents import Document

logger = logging.getLogger(__name__)


@dataclass
class RAGResponse:
    """Full response object with answer + cited sources."""
    answer: str = ""
    sources: List[Dict[str, Any]] = field(default_factory=list)
    query: str = ""
    model: str = ""
    retrieval_count: int = 0
    error: Optional[str] = None


class RAGChain:
    """
    End-to-end RAG pipeline:
      1. Retrieve relevant chunks (hybrid + rerank)
      2. Build prompt with context
      3. Stream answer from Ollama
      4. Return response with sources
    """

    def __init__(
        self,
        vector_store,
        llm_model: str = "llama3.2",
        ollama_base_url: str = "http://localhost:11434",
        top_k: int = 6,
        rerank_top_n: int = 4,
        alpha: float = 0.5,
        use_reranking: bool = True,
        temperature: float = 0.1,
        max_tokens: int = 2048,
        system_prompt: str = "",
    ):
        self.vector_store = vector_store
        self.llm_model = llm_model
        self.ollama_base_url = ollama_base_url
        self.top_k = top_k
        self.rerank_top_n = rerank_top_n
        self.alpha = alpha
        self.use_reranking = use_reranking
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.system_prompt = system_prompt

    def _get_llm(self):
        from langchain_ollama import ChatOllama
        return ChatOllama(
            model=self.llm_model,
            base_url=self.ollama_base_url,
            temperature=self.temperature,
            num_predict=self.max_tokens,
        )

    # ── Main Query Entry Points ─────────────────────────────────────────────────

    def query(
        self,
        question: str,
        filter_docs: Optional[List[str]] = None,
        chat_history: Optional[List[Dict]] = None,
    ) -> RAGResponse:
        """Non-streaming query. Returns a complete RAGResponse."""
        try:
            chunks = self._retrieve(question, filter_docs)
            if not chunks:
                return RAGResponse(
                    answer="I couldn't find relevant information in the uploaded documents to answer your question.",
                    query=question,
                    model=self.llm_model,
                )

            prompt = self._build_prompt(question, chunks, chat_history)
            llm = self._get_llm()
            response = llm.invoke(prompt)
            answer = response.content if hasattr(response, "content") else str(response)

            return RAGResponse(
                answer=answer,
                sources=self._format_sources(chunks),
                query=question,
                model=self.llm_model,
                retrieval_count=len(chunks),
            )
        except Exception as e:
            logger.error(f"RAG query failed: {e}", exc_info=True)
            return RAGResponse(error=str(e), query=question, model=self.llm_model)

    def stream_query(
        self,
        question: str,
        filter_docs: Optional[List[str]] = None,
        chat_history: Optional[List[Dict]] = None,
    ) -> Generator[str, None, None]:
        """
        Streaming query. Yields text tokens one by one.
        Final yield is a sentinel dict with sources.
        Usage:
            for chunk in chain.stream_query(q):
                if isinstance(chunk, dict):
                    sources = chunk["sources"]
                else:
                    print(chunk, end="")
        """
        try:
            chunks = self._retrieve(question, filter_docs)
            if not chunks:
                yield "I couldn't find relevant information in the uploaded documents to answer your question."
                yield {"sources": [], "retrieval_count": 0}
                return

            prompt = self._build_prompt(question, chunks, chat_history)
            llm = self._get_llm()

            for token in llm.stream(prompt):
                text = token.content if hasattr(token, "content") else str(token)
                if text:
                    yield text

            yield {"sources": self._format_sources(chunks), "retrieval_count": len(chunks)}

        except Exception as e:
            logger.error(f"RAG stream failed: {e}", exc_info=True)
            yield f"\n\n⚠️ Error: {str(e)}"
            yield {"sources": [], "retrieval_count": 0, "error": str(e)}

    # ── Retrieval ───────────────────────────────────────────────────────────────

    def _retrieve(
        self,
        question: str,
        filter_docs: Optional[List[str]] = None,
    ) -> List[Tuple[Document, float]]:
        """Hybrid search + optional reranking."""
        results = self.vector_store.hybrid_search(
            query=question,
            top_k=self.top_k,
            alpha=self.alpha,
            filter_doc_names=filter_docs,
        )
        if self.use_reranking and results:
            results = self.vector_store.rerank(
                query=question,
                results=results,
                top_n=self.rerank_top_n,
            )
        return results

    # ── Prompt Building ─────────────────────────────────────────────────────────

    def _build_prompt(
        self,
        question: str,
        chunks: List[Tuple[Document, float]],
        chat_history: Optional[List[Dict]] = None,
    ) -> List[Dict]:
        """Build the messages list for ChatOllama."""

        # Build context string
        context_parts = []
        for i, (doc, score) in enumerate(chunks, start=1):
            name = doc.metadata.get("doc_name", "Document")
            page = doc.metadata.get("page_number")
            page_str = f", page {page}" if page else ""
            context_parts.append(
                f"[Source {i}: {name}{page_str}]\n{doc.page_content}"
            )
        context = "\n\n---\n\n".join(context_parts)

        system = self.system_prompt or (
            "You are an expert document analyst. Answer ONLY from the provided context. "
            "Cite sources by their [Source N] label. "
            "If the answer is not in the context, say so clearly."
        )

        messages = [{"role": "system", "content": system}]

        # Include recent chat history (last 3 exchanges)
        if chat_history:
            for msg in chat_history[-6:]:
                messages.append({"role": msg["role"], "content": msg["content"]})

        user_content = (
            f"Context from documents:\n\n{context}\n\n"
            f"---\n\nQuestion: {question}\n\n"
            "Answer based strictly on the context above:"
        )
        messages.append({"role": "user", "content": user_content})

        return messages

    # ── Source Formatting ───────────────────────────────────────────────────────

    @staticmethod
    def _format_sources(chunks: List[Tuple[Document, float]]) -> List[Dict[str, Any]]:
        """Convert raw retrieval results to clean source dicts."""
        sources = []
        seen = set()
        for doc, score in chunks:
            meta = doc.metadata
            key = f"{meta.get('doc_id')}_{meta.get('chunk_index')}"
            if key in seen:
                continue
            seen.add(key)
            sources.append({
                "doc_name": meta.get("doc_name", "Unknown"),
                "chunk_index": meta.get("chunk_index", 0),
                "total_chunks": meta.get("total_chunks", 0),
                "page_number": meta.get("page_number"),
                "relevance_score": round(float(score), 4),
                "excerpt": doc.page_content[:300] + ("…" if len(doc.page_content) > 300 else ""),
            })
        return sources
