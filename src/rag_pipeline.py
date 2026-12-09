"""Module 4b: Retrieval-Augmented Generation (RAG) using Sentence Transformers, FAISS, and LLM."""

from __future__ import annotations

import json
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import faiss
import numpy as np
from openai import OpenAI
from sklearn.feature_extraction.text import TfidfVectorizer

from src.config import get_settings
from src.document_loader import (
    DocumentChunk,
    LoadedDocument,
    load_directory_documents,
    load_document_from_bytes,
)


@dataclass
class RetrievedChunk:
    """Single retrieved context snippet with cosine similarity score."""

    chunk_id: str
    source: str
    chunk_index: int
    text: str
    score: float


@dataclass
class RAGResponse:
    """Grounded response produced by the RAG pipeline."""

    answer: str
    retrieved_chunks: List[RetrievedChunk]
    grounded: bool
    top_score: float
    llm_mode: str
    embedding_backend: str
    should_escalate: bool


SYSTEM_PROMPT = """You are a professional, helpful AI Customer Support Specialist for NovaMart (a demo store with sample policies).
Follow these strict rules:
1. Answer ONLY using the provided Knowledge Base Context and recent conversation context.
2. NEVER invent, guess, or extrapolate company policies, pricing, refund timelines, or guarantees that are not explicitly stated in the context.
3. If the context does not contain enough information to answer the customer's question accurately, clearly state:
   "I do not have enough information in the company knowledge base to answer that accurately."
   and offer to create a support ticket for a human agent.
4. Do NOT pretend a human support agent has already been contacted.
5. Cite the relevant source document name(s) naturally at the end of your response.
6. Be concise, polite, and clear."""


class RAGPipeline:
    """Manages document embeddings, FAISS vector indexing, retrieval, and grounded LLM generation."""

    def __init__(
        self,
        vector_store_dir: Optional[Path] = None,
        knowledge_base_dir: Optional[Path] = None,
        min_similarity_score: float = 0.25,
    ) -> None:
        self.settings = get_settings()
        self.vector_store_dir = vector_store_dir or self.settings.vector_store_dir
        self.knowledge_base_dir = knowledge_base_dir or self.settings.knowledge_base_dir
        self.min_similarity_score = min_similarity_score

        self.vector_store_dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.vector_store_dir / "knowledge.faiss"
        self.meta_path = self.vector_store_dir / "chunks_meta.json"
        self.tfidf_path = self.vector_store_dir / "tfidf_fallback.pkl"

        self.chunks: List[Dict[str, Any]] = []
        self.faiss_index: Optional[faiss.Index] = None
        self.embedder = None
        self.embedding_backend = "uninitialized"
        self.tfidf_vectorizer: Optional[TfidfVectorizer] = None
        self.tfidf_matrix = None

        self._init_embedder()
        self._load_or_build_index()

    def _init_embedder(self) -> None:
        """Load SentenceTransformer embedding model; fallback to TF-IDF if offline."""
        try:
            import truststore

            truststore.inject_into_ssl()
        except Exception:
            pass
        try:
            from sentence_transformers import SentenceTransformer

            self.embedder = SentenceTransformer(self.settings.embedding_model)
            self.embedding_backend = f"sentence-transformers ({self.settings.embedding_model})"
        except Exception:
            self.embedder = None
            self.embedding_backend = "tfidf-fallback"
            # TF-IDF cosine similarity over short queries vs 550-char chunks is naturally lower
            if self.min_similarity_score > 0.14:
                self.min_similarity_score = 0.14

    def _encode_texts(self, texts: List[str]) -> np.ndarray:
        """Encode texts into L2-normalized float32 vectors for FAISS cosine search."""
        if self.embedder is not None:
            vectors = self.embedder.encode(
                texts,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            return np.asarray(vectors, dtype="float32")

        # Fallback: TF-IDF vectors normalized to unit length for FAISS IndexFlatIP
        if self.tfidf_vectorizer is None:
            self.tfidf_vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=2048)
            mat = self.tfidf_vectorizer.fit_transform(texts).toarray().astype("float32")
        else:
            mat = self.tfidf_vectorizer.transform(texts).toarray().astype("float32")
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return mat / norms

    def rebuild_index(self, documents: Optional[List[LoadedDocument]] = None) -> int:
        """Rebuild FAISS index from all documents in knowledge_base_dir (or provided docs)."""
        docs = documents if documents is not None else load_directory_documents(self.knowledge_base_dir)
        all_chunks: List[Dict[str, Any]] = []
        for doc in docs:
            for ch in doc.chunks:
                all_chunks.append(
                    {
                        "chunk_id": ch.chunk_id,
                        "source": ch.source,
                        "chunk_index": ch.chunk_index,
                        "text": ch.text,
                        "char_count": ch.char_count,
                    }
                )

        self.chunks = all_chunks
        if not all_chunks:
            self.faiss_index = None
            return 0

        texts = [c["text"] for c in all_chunks]
        if self.embedder is None:
            # Refit TF-IDF vectorizer on corpus when building fallback index
            self.tfidf_vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=2048)
            mat = self.tfidf_vectorizer.fit_transform(texts).toarray().astype("float32")
            norms = np.linalg.norm(mat, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            embeddings = mat / norms
            with self.tfidf_path.open("wb") as f:
                pickle.dump(self.tfidf_vectorizer, f)
        else:
            embeddings = self._encode_texts(texts)

        dim = embeddings.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(embeddings)
        self.faiss_index = index

        faiss.write_index(index, str(self.index_path))
        with self.meta_path.open("w", encoding="utf-8") as f:
            json.dump(
                {
                    "embedding_backend": self.embedding_backend,
                    "chunks": self.chunks,
                },
                f,
                indent=2,
            )
        return len(all_chunks)

    def _load_or_build_index(self) -> None:
        """Load persisted FAISS index if backend matches; otherwise rebuild."""
        if self.index_path.exists() and self.meta_path.exists():
            try:
                with self.meta_path.open("r", encoding="utf-8") as f:
                    meta = json.load(f)
                saved_backend = meta.get("embedding_backend")
                if saved_backend == self.embedding_backend:
                    self.chunks = meta.get("chunks", [])
                    self.faiss_index = faiss.read_index(str(self.index_path))
                    if self.embedding_backend == "tfidf-fallback" and self.tfidf_path.exists():
                        with self.tfidf_path.open("rb") as tf:
                            self.tfidf_vectorizer = pickle.load(tf)
                    if self.chunks and self.faiss_index is not None:
                        return
            except Exception:
                pass
        self.rebuild_index()

    def add_document_bytes(self, filename: str, data: bytes) -> LoadedDocument:
        """Validate, save to knowledge_base_dir, and rebuild vector index."""
        loaded = load_document_from_bytes(filename, data)
        dest_path = self.knowledge_base_dir / loaded.filename
        dest_path.write_bytes(data)
        self.rebuild_index()
        return loaded

    def retrieve(self, query: str, top_k: int = 4) -> List[RetrievedChunk]:
        """Retrieve top-k most relevant knowledge chunks for a customer query."""
        if not query.strip() or self.faiss_index is None or not self.chunks:
            return []

        query_vec = self._encode_texts([query])
        k = min(top_k, len(self.chunks))
        scores, indices = self.faiss_index.search(query_vec, k)

        results: List[RetrievedChunk] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.chunks):
                continue
            chunk = self.chunks[int(idx)]
            results.append(
                RetrievedChunk(
                    chunk_id=chunk["chunk_id"],
                    source=chunk["source"],
                    chunk_index=chunk["chunk_index"],
                    text=chunk["text"],
                    score=round(float(score), 4),
                )
            )
        return results

    def _generate_with_llm(
        self,
        query: str,
        retrieved: List[RetrievedChunk],
        conversation_history: Optional[List[Dict[str, str]]] = None,
    ) -> str:
        """Generate grounded response using OpenAI-compatible Chat Completions API."""
        context_blocks = []
        for i, ch in enumerate(retrieved, start=1):
            context_blocks.append(
                f"[Source {i}: {ch.source} | similarity={ch.score:.2f}]\n{ch.text}"
            )
        context_str = "\n\n---\n\n".join(context_blocks)

        messages: List[Dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
        if conversation_history:
            # Keep last 6 turns for bounded context
            for msg in conversation_history[-6:]:
                role = msg.get("role", "user")
                if role in {"user", "assistant"} and msg.get("content"):
                    messages.append({"role": role, "content": msg["content"]})

        user_prompt = (
            f"Knowledge Base Context:\n{context_str}\n\n"
            f"Customer Question: {query}\n\n"
            "Provide a clear, accurate answer grounded strictly in the Knowledge Base Context above."
        )
        messages.append({"role": "user", "content": user_prompt})

        client = OpenAI(
            api_key=self.settings.openai_api_key,
            base_url=self.settings.openai_base_url,
        )
        completion = client.chat.completions.create(
            model=self.settings.llm_model,
            messages=messages,
            temperature=self.settings.llm_temperature,
            max_tokens=self.settings.llm_max_tokens,
        )
        return (completion.choices[0].message.content or "").strip()

    def _generate_extractive_response(
        self,
        query: str,
        retrieved: List[RetrievedChunk],
    ) -> str:
        """Deterministic extractive answer when no external LLM API key is configured."""
        relevant = [c for c in retrieved if c.score >= self.min_similarity_score]
        if not relevant:
            return (
                "I do not have enough information in the company knowledge base to answer "
                "that accurately. Would you like me to create a support ticket so a human "
                "agent can review your request?"
            )

        top_chunks = relevant[:2]
        sources = sorted({c.source for c in top_chunks})
        excerpts = []
        for ch in top_chunks:
            cleaned_excerpt = ch.text.strip()
            if len(cleaned_excerpt) > 480:
                cleaned_excerpt = cleaned_excerpt[:477].rsplit(" ", 1)[0] + "..."
            excerpts.append(cleaned_excerpt)

        joined = "\n\n".join(excerpts)
        source_list = ", ".join(sources)
        return (
            f"Based on our policy documentation, here is the relevant information:\n\n"
            f"{joined}\n\n"
            f"*Source(s): {source_list}*"
        )

    def answer(
        self,
        query: str,
        conversation_history: Optional[List[Dict[str, str]]] = None,
        top_k: int = 4,
    ) -> RAGResponse:
        """Retrieve relevant knowledge chunks and generate a grounded response."""
        retrieved = self.retrieve(query, top_k=top_k)
        top_score = retrieved[0].score if retrieved else 0.0
        relevant = [c for c in retrieved if c.score >= self.min_similarity_score]
        grounded = len(relevant) > 0

        if not grounded:
            return RAGResponse(
                answer=(
                    "I do not have enough information in the company knowledge base to answer "
                    "that accurately. You can click **Create Support Ticket** below to submit "
                    "your question for human review."
                ),
                retrieved_chunks=retrieved,
                grounded=False,
                top_score=top_score,
                llm_mode="grounded_refusal",
                embedding_backend=self.embedding_backend,
                should_escalate=True,
            )

        if self.settings.openai_api_key:
            try:
                answer_text = self._generate_with_llm(query, relevant, conversation_history)
                return RAGResponse(
                    answer=answer_text,
                    retrieved_chunks=relevant,
                    grounded=True,
                    top_score=top_score,
                    llm_mode=f"openai ({self.settings.llm_model})",
                    embedding_backend=self.embedding_backend,
                    should_escalate=False,
                )
            except Exception as exc:
                # Fall back gracefully to extractive mode without exposing secrets
                fallback_text = self._generate_extractive_response(query, relevant)
                return RAGResponse(
                    answer=(
                        f"{fallback_text}\n\n"
                        f"*(Note: External LLM generation was unavailable [{type(exc).__name__}]; "
                        f"showing direct knowledge-base excerpt.)*"
                    ),
                    retrieved_chunks=relevant,
                    grounded=True,
                    top_score=top_score,
                    llm_mode="extractive_fallback",
                    embedding_backend=self.embedding_backend,
                    should_escalate=False,
                )

        answer_text = self._generate_extractive_response(query, relevant)
        return RAGResponse(
            answer=answer_text,
            retrieved_chunks=relevant,
            grounded=True,
            top_score=top_score,
            llm_mode="extractive_local",
            embedding_backend=self.embedding_backend,
            should_escalate=False,
        )
