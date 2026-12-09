"""Offline RAG retrieval evaluation benchmark for Doc Lens Hybrid Search (FAISS + BM25 RRF)."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.rag import VectorEngine  # noqa: E402


class _DeterministicEmbedClient:
    """Offline embedding mock that simulates semantic + noisy dense vectors."""

    def __init__(self, dim: int = 16) -> None:
        self.models = self
        self._dim = dim

    def embed_content(self, model: str, contents: list[str]):
        embeddings = []
        for text in contents:
            vec = [0.01] * self._dim
            for word in text.lower().split():
                vec[sum(ord(c) for c in word) % self._dim] += 1.0
            embeddings.append(SimpleNamespace(values=vec))
        return SimpleNamespace(embeddings=embeddings)


CORPUS = [
    {"source_file": "invoice_1042.pdf", "page_number": 1, "text": "Invoice #INV-1042 from Acme Cloud Services. Total Due: $4,250.00 by 2026-03-31."},
    {"source_file": "msa_2026.docx", "page_number": 1, "text": "Master Services Agreement between Northstar Labs and Acme Cloud Services. Payment terms: Net 30 days."},
    {"source_file": "msa_2026.docx", "page_number": 2, "text": "Termination clause: Either party may terminate with 60 days written notice."},
    {"source_file": "sow_alpha.pdf", "page_number": 1, "text": "Statement of Work Alpha. Deliverable: Multimodal OCR Pipeline. Budget cap: $12,000."},
    {"source_file": "receipt_88.png", "page_number": 1, "text": "Hardware receipt #REC-88. GPU workstation rental $650.00 paid via corporate card."},
]

EVAL_CASES = [
    ("What is the total due on INV-1042?", "invoice_1042.pdf"),
    ("What are the payment terms in the MSA?", "msa_2026.docx"),
    ("How many days notice is required for termination?", "msa_2026.docx"),
    ("What is the budget cap for SOW Alpha?", "sow_alpha.pdf"),
    ("How much was paid on receipt REC-88?", "receipt_88.png"),
]


def run_benchmark(top_k: int = 3) -> float:
    """Run retrieval Hit@k benchmark and return hit rate."""
    engine = VectorEngine(_DeterministicEmbedClient(), chunk_size=500, overlap=50)
    engine.chunk_pages(CORPUS)
    engine.build_index()

    hits = 0
    for question, expected_source in EVAL_CASES:
        results = engine.retrieve(question, top_k=top_k)
        sources = [r.source_file for r in results]
        matched = expected_source in sources
        hits += int(matched)
        status = "PASS" if matched else "FAIL"
        print(f"[{status}] Q: {question} -> {sources}")

    hit_rate = hits / len(EVAL_CASES)
    print(f"\nHybrid Retrieval Hit@{top_k}: {hits}/{len(EVAL_CASES)} ({hit_rate:.0%})")
    return hit_rate


if __name__ == "__main__":
    score = run_benchmark(top_k=3)
    if score < 1.0:
        sys.exit(1)
