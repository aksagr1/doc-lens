"""Hybrid retrieval (FAISS dense + BM25 RRF), Gemini embeddings, and grounded Q&A."""

from __future__ import annotations

import math
import re
import time
from collections import Counter
from dataclasses import dataclass
from typing import Any

import faiss
import numpy as np
from google.genai import types

from core.llm import generate_with_fallback, get_active_model
from core.schemas import GroundedAnswer, QueryTrace

EMBEDDING_MODELS = ("gemini-embedding-001", "text-embedding-004")
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer for BM25 lexical matching."""
    return _TOKEN_RE.findall(text.lower())


@dataclass
class TextChunk:
    """A single indexed text chunk with provenance metadata."""

    source_file: str
    page_number: int
    text: str


class VectorEngine:
    """In-memory Hybrid (FAISS + BM25 RRF) store + Gemini grounded Q&A."""

    def __init__(self, client: Any, chunk_size: int = 1000, overlap: int = 150) -> None:
        if overlap >= chunk_size:
            raise ValueError("overlap must be smaller than chunk_size")
        self.client = client
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.chunks: list[TextChunk] = []
        self.index: faiss.IndexFlatIP | None = None
        self._embedding_model: str | None = None
        self._tokenized_chunks: list[list[str]] = []
        self._idf: dict[str, float] = {}
        self._avg_doc_len: float = 1.0
        self.last_trace: QueryTrace | None = None

    def chunk_pages(self, pages: list[dict[str, Any]]) -> int:
        """Split extracted pages into overlapping chunks and append to store."""
        added = 0
        step = self.chunk_size - self.overlap

        for page in pages:
            text = (page.get("text") or "").strip()
            if not text:
                continue
            source_file = str(page.get("source_file", "unknown"))
            page_number = int(page.get("page_number", 1))

            for start in range(0, len(text), step):
                chunk_text = text[start : start + self.chunk_size].strip()
                if chunk_text:
                    self.chunks.append(
                        TextChunk(
                            source_file=source_file,
                            page_number=page_number,
                            text=chunk_text,
                        )
                    )
                    added += 1
                if start + self.chunk_size >= len(text):
                    break

        return added

    def _embed_texts(self, texts: list[str]) -> np.ndarray:
        """Embed a list of strings using Gemini embeddings, returning L2-normalized float32."""
        models_to_try = (
            [self._embedding_model] if self._embedding_model else list(EMBEDDING_MODELS)
        )

        last_error: Exception | None = None
        for model_name in models_to_try:
            try:
                vectors: list[list[float]] = []
                batch_size = 100
                for i in range(0, len(texts), batch_size):
                    batch = texts[i : i + batch_size]
                    response = self.client.models.embed_content(
                        model=model_name,
                        contents=batch,
                    )
                    for emb in response.embeddings:
                        vectors.append(list(emb.values))

                self._embedding_model = model_name
                arr = np.array(vectors, dtype=np.float32)
                faiss.normalize_L2(arr)
                return arr
            except Exception as exc:  # noqa: BLE001
                last_error = exc

        raise RuntimeError(f"Failed to generate embeddings: {last_error}") from last_error

    def _build_bm25(self) -> None:
        """Precompute BM25 term statistics over all chunks."""
        self._tokenized_chunks = [_tokenize(c.text) for c in self.chunks]
        n_docs = len(self._tokenized_chunks)
        if n_docs == 0:
            self._idf = {}
            self._avg_doc_len = 1.0
            return

        self._avg_doc_len = sum(len(t) for t in self._tokenized_chunks) / n_docs or 1.0
        df: Counter[str] = Counter()
        for tokens in self._tokenized_chunks:
            df.update(set(tokens))

        self._idf = {
            term: math.log((n_docs - freq + 0.5) / (freq + 0.5) + 1.0)
            for term, freq in df.items()
        }

    def _bm25_scores(self, query: str, k1: float = 1.5, b: float = 0.75) -> list[float]:
        """Compute BM25 relevance scores for all chunks."""
        q_tokens = _tokenize(query)
        if not q_tokens or not self._tokenized_chunks:
            return [0.0] * len(self.chunks)

        scores: list[float] = []
        for doc_tokens in self._tokenized_chunks:
            tf = Counter(doc_tokens)
            doc_len = len(doc_tokens) or 1
            score = 0.0
            for term in q_tokens:
                if term not in tf:
                    continue
                idf = self._idf.get(term, 0.0)
                freq = tf[term]
                denom = freq + k1 * (1.0 - b + b * (doc_len / self._avg_doc_len))
                score += idf * (freq * (k1 + 1.0)) / denom
            scores.append(score)
        return scores

    def build_index(self) -> None:
        """Build or rebuild the FAISS + BM25 hybrid index over all chunks."""
        if not self.chunks:
            self.index = None
            self._tokenized_chunks = []
            self._idf = {}
            return

        texts = [c.text for c in self.chunks]
        embeddings = self._embed_texts(texts)
        dim = embeddings.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(embeddings)
        self.index = index
        self._build_bm25()

    def retrieve(
        self,
        question: str,
        top_k: int = 5,
        source_filter: str | None = None,
    ) -> list[TextChunk]:
        """Retrieve top-k chunks using Hybrid Search (FAISS dense + BM25 via RRF)."""
        if self.index is None or not self.chunks:
            return []

        n = len(self.chunks)
        allowed = (
            {i for i, c in enumerate(self.chunks) if c.source_file == source_filter}
            if source_filter and source_filter != "All Documents"
            else set(range(n))
        )
        if not allowed:
            return []

        k = min(top_k, len(allowed))
        pool_k = min(max(k * 4, 15), n)

        # Dense FAISS ranking
        q_vec = self._embed_texts([question])
        _, dense_indices = self.index.search(q_vec, pool_k)
        dense_ranks = {
            int(idx): rank
            for rank, idx in enumerate(dense_indices[0], start=1)
            if 0 <= idx < n and idx in allowed
        }

        # Lexical BM25 ranking
        bm25 = self._bm25_scores(question)
        bm25_sorted = sorted(allowed, key=lambda i: bm25[i], reverse=True)[:pool_k]
        bm25_ranks = {
            idx: rank
            for rank, idx in enumerate(bm25_sorted, start=1)
            if bm25[idx] > 0.0
        }

        # Reciprocal Rank Fusion (RRF, constant=60)
        rrf_scores: dict[int, float] = {}
        for idx in set(dense_ranks) | set(bm25_ranks):
            score = 0.0
            if idx in dense_ranks:
                score += 1.0 / (60 + dense_ranks[idx])
            if idx in bm25_ranks:
                score += 1.0 / (60 + bm25_ranks[idx])
            rrf_scores[idx] = score

        if not rrf_scores:
            return [self.chunks[idx] for idx in sorted(allowed)[:k]]

        top_indices = sorted(rrf_scores, key=lambda i: rrf_scores[i], reverse=True)[:k]
        return [self.chunks[idx] for idx in top_indices]

    def query(
        self,
        question: str,
        top_k: int = 5,
        persona: str = "General Analyst",
        chat_history: list[dict[str, Any]] | None = None,
        source_filter: str | None = None,
    ) -> GroundedAnswer:
        """Answer a question strictly grounded in retrieved document chunks."""
        t0 = time.perf_counter()

        # Include recent user questions to help resolve follow-ups during retrieval
        retrieval_query = question
        if chat_history:
            recent_qs = [t["question"] for t in chat_history[-2:] if t.get("question")]
            if recent_qs:
                retrieval_query = f"{' '.join(recent_qs)} {question}"

        retrieved = self.retrieve(
            retrieval_query, top_k=top_k, source_filter=source_filter
        )
        retrieval_ms = (time.perf_counter() - t0) * 1000.0

        if not retrieved:
            self.last_trace = QueryTrace(
                model_used=get_active_model(),
                retrieval_ms=round(retrieval_ms, 1),
                llm_ms=0.0,
                total_ms=round((time.perf_counter() - t0) * 1000.0, 1),
                chunks_searched=len(self.chunks),
                chunks_used=0,
            )
            return GroundedAnswer(
                answer="No indexed document content is available for this selection. Upload documents first.",
                is_grounded=False,
                citations=[],
                follow_up_questions=[],
            )

        context_blocks = []
        for idx, chunk in enumerate(retrieved, start=1):
            context_blocks.append(
                f"[{idx}] Source: {chunk.source_file} | Page: {chunk.page_number}\n{chunk.text}"
            )
        context = "\n\n---\n\n".join(context_blocks)

        history_block = ""
        if chat_history:
            turns = []
            for t in chat_history[-3:]:
                turns.append(f"User: {t.get('question', '')}\nAssistant: {t.get('answer', '')[:300]}")
            history_block = "\nRECENT CONVERSATION:\n" + "\n---\n".join(turns) + "\n"

        persona_instructions = {
            "General Analyst": "Provide a clear, balanced, well-structured answer.",
            "Executive Brief": "Respond in crisp executive bullets (3-5 bullets max) with the bottom-line insight first.",
            "Legal & Risk Reviewer": "Focus on obligations, liabilities, deadlines, and missing or ambiguous clauses.",
            "Recruiter / HR Screener": "Evaluate candidate skills, experience depth, achievements, and potential gaps.",
            "Finance Auditor": "Focus on monetary totals, taxes, payment terms, dates, and numerical consistency.",
        }.get(persona, "Provide a clear, balanced, well-structured answer.")

        prompt = (
            "You are Doc Lens, a strict citation-grounded document Q&A assistant.\n"
            f"Active Lens / Persona: {persona} — {persona_instructions}\n"
            "Answer the user's question using ONLY the retrieved document excerpts below.\n"
            "Rules:\n"
            "1. If the answer is not supported by the excerpts, set is_grounded=false and clearly state what is missing.\n"
            "2. If supported, set is_grounded=true and cite exact source_file, page_number, and a short verbatim snippet.\n"
            "3. Never invent facts, numbers, or citations.\n"
            "4. Populate follow_up_questions with 3 short, high-value next questions grounded in these documents.\n"
            f"{history_block}\n"
            f"RETRIEVED EXCERPTS:\n{context}\n\n"
            f"QUESTION: {question}"
        )

        t_llm = time.perf_counter()
        response = generate_with_fallback(
            client=self.client,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=GroundedAnswer,
                temperature=0.1,
            ),
        )
        llm_ms = (time.perf_counter() - t_llm) * 1000.0
        total_ms = (time.perf_counter() - t0) * 1000.0

        self.last_trace = QueryTrace(
            model_used=get_active_model(),
            retrieval_ms=round(retrieval_ms, 1),
            llm_ms=round(llm_ms, 1),
            total_ms=round(total_ms, 1),
            chunks_searched=len(self.chunks),
            chunks_used=len(retrieved),
        )

        if response.parsed is not None:
            return response.parsed
        return GroundedAnswer.model_validate_json(response.text)
