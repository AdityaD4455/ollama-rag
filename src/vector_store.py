"""
Vector Store Manager
Wraps ChromaDB with:
  - Persistent storage
  - Hybrid retrieval (dense vector + BM25 sparse)
  - Cross-encoder re-ranking
  - Per-document management (add / delete)
"""

import logging
from typing import List, Tuple, Dict, Any, Optional
from pathlib import Path

from langchain_core.documents import Document

logger = logging.getLogger(__name__)


class VectorStoreManager:
    """
    Manages ChromaDB vector store with hybrid search capabilities.
    """

    def __init__(
        self,
        persist_dir: str,
        collection_name: str,
        embed_model: str = "nomic-embed-text",
        ollama_base_url: str = "http://localhost:11434",
    ):
        self.persist_dir = persist_dir
        self.collection_name = collection_name
        self.embed_model = embed_model
        self.ollama_base_url = ollama_base_url
        self._vectorstore = None
        self._bm25_index = None
        self._bm25_docs: List[Document] = []

        Path(persist_dir).mkdir(parents=True, exist_ok=True)

    # ── Embeddings ─────────────────────────────────────────────────────────────

    def _get_embeddings(self):
        from langchain_ollama import OllamaEmbeddings
        return OllamaEmbeddings(
            model=self.embed_model,
            base_url=self.ollama_base_url,
        )

    # ── Store Lifecycle ────────────────────────────────────────────────────────

    def load_or_create(self):
        """Load existing ChromaDB or create a fresh one."""
        from langchain_chroma import Chroma
        self._vectorstore = Chroma(
            collection_name=self.collection_name,
            embedding_function=self._get_embeddings(),
            persist_directory=self.persist_dir,
        )
        self._rebuild_bm25()
        doc_count = self._vectorstore._collection.count()
        logger.info(f"Vector store loaded — {doc_count} chunks indexed")
        return self

    def add_documents(self, docs: List[Document], batch_size: int = 50) -> int:
        """
        Add documents to the vector store in batches.
        Returns number of chunks added.
        """
        if self._vectorstore is None:
            self.load_or_create()

        # Deduplicate: skip chunks already indexed for this doc_id
        existing_ids = self._get_existing_doc_ids()
        new_docs = [
            d for d in docs
            if d.metadata.get("doc_id") not in existing_ids
        ]

        if not new_docs:
            logger.info("All documents already indexed — skipping")
            return 0

        # Add in batches to avoid OOM
        for i in range(0, len(new_docs), batch_size):
            batch = new_docs[i:i + batch_size]
            texts = [d.page_content for d in batch]
            metadatas = [d.metadata for d in batch]
            ids = [
                f"{d.metadata['doc_id']}_{d.metadata['chunk_index']}"
                for d in batch
            ]
            self._vectorstore._collection.add(
                documents=texts,
                metadatas=metadatas,
                ids=ids,
                embeddings=self._get_embeddings().embed_documents(texts),
            )
            logger.info(f"Indexed batch {i // batch_size + 1} ({len(batch)} chunks)")

        self._rebuild_bm25()
        return len(new_docs)

    def delete_document(self, doc_name: str) -> int:
        """Delete all chunks belonging to a document by name."""
        if self._vectorstore is None:
            return 0

        results = self._vectorstore._collection.get(
            where={"doc_name": doc_name}
        )
        ids = results.get("ids", [])
        if ids:
            self._vectorstore._collection.delete(ids=ids)
            self._rebuild_bm25()
        logger.info(f"Deleted '{doc_name}' — {len(ids)} chunks removed")
        return len(ids)

    def clear_all(self):
        """Wipe the entire collection."""
        if self._vectorstore:
            self._vectorstore._collection.delete(
                ids=self._vectorstore._collection.get()["ids"]
            )
            self._bm25_index = None
            self._bm25_docs = []

    # ── Retrieval ──────────────────────────────────────────────────────────────

    def hybrid_search(
        self,
        query: str,
        top_k: int = 6,
        alpha: float = 0.5,
        filter_doc_names: Optional[List[str]] = None,
    ) -> List[Tuple[Document, float]]:
        """
        Hybrid retrieval: weighted combination of dense vector + BM25 scores.
        alpha=1.0 → pure dense, alpha=0.0 → pure BM25
        """
        if self._vectorstore is None or self._vectorstore._collection.count() == 0:
            return []

        # Build optional where filter
        where = None
        if filter_doc_names:
            if len(filter_doc_names) == 1:
                where = {"doc_name": filter_doc_names[0]}
            else:
                where = {"$or": [{"doc_name": n} for n in filter_doc_names]}

        # Dense retrieval
        dense_results = self._dense_search(query, top_k * 2, where)

        # BM25 retrieval
        bm25_results = self._bm25_search(query, top_k * 2, filter_doc_names)

        # Reciprocal Rank Fusion
        fused = self._rrf_fusion(dense_results, bm25_results, alpha=alpha)

        return fused[:top_k]

    def rerank(
        self,
        query: str,
        results: List[Tuple[Document, float]],
        top_n: int = 4,
    ) -> List[Tuple[Document, float]]:
        """
        Simple cross-attention re-ranking using query–chunk similarity.
        Falls back to original order if sentence-transformers not available.
        """
        if not results:
            return results
        try:
            from sentence_transformers import CrossEncoder
            model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
            pairs = [(query, doc.page_content) for doc, _ in results]
            scores = model.predict(pairs)
            reranked = sorted(
                zip([doc for doc, _ in results], scores),
                key=lambda x: x[1],
                reverse=True,
            )
            return [(doc, float(score)) for doc, score in reranked[:top_n]]
        except Exception as e:
            logger.warning(f"Re-ranking unavailable: {e}. Using original order.")
            return results[:top_n]

    # ── Stats ──────────────────────────────────────────────────────────────────

    def get_stats(self) -> Dict[str, Any]:
        """Return collection statistics."""
        if self._vectorstore is None:
            return {"total_chunks": 0, "documents": []}

        all_meta = self._vectorstore._collection.get(include=["metadatas"])["metadatas"] or []
        doc_map: Dict[str, int] = {}
        for m in all_meta:
            name = m.get("doc_name", "unknown")
            doc_map[name] = doc_map.get(name, 0) + 1

        return {
            "total_chunks": len(all_meta),
            "documents": [
                {"name": name, "chunks": count}
                for name, count in sorted(doc_map.items())
            ],
        }

    def list_document_names(self) -> List[str]:
        stats = self.get_stats()
        return [d["name"] for d in stats["documents"]]

    # ── Private helpers ────────────────────────────────────────────────────────

    def _dense_search(
        self,
        query: str,
        k: int,
        where: Optional[Dict] = None,
    ) -> List[Tuple[Document, float]]:
        try:
            kwargs = {"k": k, "query": query}
            if where:
                kwargs["filter"] = where
            results = self._vectorstore.similarity_search_with_relevance_scores(**kwargs)
            return results
        except Exception as e:
            logger.warning(f"Dense search error: {e}")
            return []

    def _bm25_search(
        self,
        query: str,
        k: int,
        filter_doc_names: Optional[List[str]] = None,
    ) -> List[Tuple[Document, float]]:
        if self._bm25_index is None or not self._bm25_docs:
            return []
        try:
            from rank_bm25 import BM25Okapi
            tokens = query.lower().split()
            scores = self._bm25_index.get_scores(tokens)
            scored = list(zip(self._bm25_docs, scores))
            if filter_doc_names:
                scored = [
                    (d, s) for d, s in scored
                    if d.metadata.get("doc_name") in filter_doc_names
                ]
            scored.sort(key=lambda x: x[1], reverse=True)
            return scored[:k]
        except Exception as e:
            logger.warning(f"BM25 search error: {e}")
            return []

    def _rrf_fusion(
        self,
        dense: List[Tuple[Document, float]],
        bm25: List[Tuple[Document, float]],
        alpha: float = 0.5,
        k: int = 60,
    ) -> List[Tuple[Document, float]]:
        """Reciprocal Rank Fusion with alpha weighting."""
        scores: Dict[str, float] = {}
        doc_map: Dict[str, Document] = {}

        for rank, (doc, _) in enumerate(dense):
            uid = f"{doc.metadata.get('doc_id')}_{doc.metadata.get('chunk_index')}"
            scores[uid] = scores.get(uid, 0) + alpha * (1.0 / (k + rank + 1))
            doc_map[uid] = doc

        for rank, (doc, _) in enumerate(bm25):
            uid = f"{doc.metadata.get('doc_id')}_{doc.metadata.get('chunk_index')}"
            scores[uid] = scores.get(uid, 0) + (1 - alpha) * (1.0 / (k + rank + 1))
            doc_map[uid] = doc

        sorted_ids = sorted(scores, key=lambda x: scores[x], reverse=True)
        return [(doc_map[uid], scores[uid]) for uid in sorted_ids]

    def _rebuild_bm25(self):
        """Rebuild the in-memory BM25 index from all stored chunks."""
        try:
            from rank_bm25 import BM25Okapi
            all_data = self._vectorstore._collection.get(include=["documents", "metadatas"])
            texts = all_data.get("documents") or []
            metas = all_data.get("metadatas") or []
            if not texts:
                self._bm25_index = None
                self._bm25_docs = []
                return
            self._bm25_docs = [
                Document(page_content=t, metadata=m)
                for t, m in zip(texts, metas)
            ]
            tokenized = [t.lower().split() for t in texts]
            self._bm25_index = BM25Okapi(tokenized)
            logger.info(f"BM25 index rebuilt with {len(texts)} chunks")
        except ImportError:
            logger.warning("rank-bm25 not installed — BM25 retrieval disabled")

    def _get_existing_doc_ids(self) -> set:
        meta = self._vectorstore._collection.get(include=["metadatas"])["metadatas"] or []
        return {m.get("doc_id") for m in meta}
