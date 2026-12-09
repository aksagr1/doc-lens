"""Unit tests for Doc Lens core modules (offline, mocked Gemini client)."""

from __future__ import annotations

import io
from types import SimpleNamespace

import pytest
from docx import Document
from PIL import Image

from core.agent import (
    analyze_document,
    extract_custom_fields,
    generate_studio_artifact,
    run_audit_agent,
    run_audit_matrix,
    scan_and_redact_pii,
)
from core.ingestion import compute_file_hash, extract_text_from_file
from core.rag import VectorEngine
from core.schemas import (
    AuditDiscrepancy,
    AuditReport,
    Citation,
    DocumentAnalysis,
    ExtractedField,
    GroundedAnswer,
)


class _FakeUpload:
    def __init__(self, name: str, data: bytes) -> None:
        self.name = name
        self._data = data

    def getvalue(self) -> bytes:
        return self._data


class _FakeModels:
    def __init__(self, generate_result=None, embed_dim: int = 8) -> None:
        self._generate_result = generate_result
        self._embed_dim = embed_dim

    def embed_content(self, model: str, contents: list[str]):
        embeddings = []
        for idx, text in enumerate(contents):
            vec = [0.0] * self._embed_dim
            vec[idx % self._embed_dim] = 1.0
            if "invoice" in text.lower():
                vec[0] += 0.5
            embeddings.append(SimpleNamespace(values=vec))
        return SimpleNamespace(embeddings=embeddings)

    def generate_content(self, model: str, contents, config=None):
        if callable(self._generate_result):
            return self._generate_result(model, contents, config)
        return self._generate_result


class _FakeClient:
    def __init__(self, generate_result=None, embed_dim: int = 8) -> None:
        self.models = _FakeModels(generate_result=generate_result, embed_dim=embed_dim)


def test_compute_file_hash_deterministic() -> None:
    assert compute_file_hash(b"hello") == compute_file_hash(b"hello")
    assert compute_file_hash(b"hello") != compute_file_hash(b"world")


def test_extract_docx_paragraphs_and_tables() -> None:
    doc = Document()
    doc.add_paragraph("Contract Agreement")
    table = doc.add_table(rows=1, cols=2)
    table.rows[0].cells[0].text = "Total"
    table.rows[0].cells[1].text = "$1,250"

    buf = io.BytesIO()
    doc.save(buf)

    pages = extract_text_from_file(_FakeUpload("contract.docx", buf.getvalue()), _FakeClient())
    assert len(pages) == 1
    assert pages[0]["source_file"] == "contract.docx"
    assert "Contract Agreement" in pages[0]["text"]
    assert "Total | $1,250" in pages[0]["text"]


def test_extract_image_runs_vision_ocr() -> None:
    img = Image.new("RGB", (32, 32), color="white")
    buf = io.BytesIO()
    img.save(buf, format="PNG")

    client = _FakeClient(generate_result=SimpleNamespace(text="Invoice #1042\nTotal: $500"))
    pages = extract_text_from_file(_FakeUpload("scan.png", buf.getvalue()), client)
    assert len(pages) == 1
    assert "Invoice #1042" in pages[0]["text"]


def test_unsupported_extension_raises() -> None:
    with pytest.raises(ValueError, match="Unsupported file format"):
        extract_text_from_file(_FakeUpload("notes.txt", b"abc"), _FakeClient())


def test_vector_engine_chunk_index_and_query() -> None:
    expected = GroundedAnswer(
        answer="The invoice total is $500.",
        is_grounded=True,
        citations=[Citation(source_file="inv.pdf", page_number=1, snippet="Total: $500")],
    )
    client = _FakeClient(generate_result=SimpleNamespace(parsed=expected, text=""))
    engine = VectorEngine(client, chunk_size=50, overlap=10)

    added = engine.chunk_pages(
        [{"source_file": "inv.pdf", "page_number": 1, "text": "Invoice #1042. Total: $500."}]
    )
    assert added == 1
    engine.build_index()

    ans = engine.query("What is the invoice total?")
    assert ans.is_grounded is True
    assert "$500" in ans.answer
    assert ans.citations[0].source_file == "inv.pdf"
    assert engine.last_trace is not None
    assert engine.last_trace.chunks_used == 1
    assert engine.last_trace.total_ms >= 0.0


def test_vector_engine_empty_query() -> None:
    engine = VectorEngine(_FakeClient())
    ans = engine.query("Anything?")
    assert ans.is_grounded is False
    assert ans.citations == []


def test_analyze_document_empty_and_structured() -> None:
    empty_res = analyze_document("   ", "blank.pdf", _FakeClient())
    assert empty_res.doc_type == "Unreadable / Empty"
    assert "Document Text" in empty_res.missing_fields

    parsed = DocumentAnalysis(
        doc_type="Invoice",
        confidence=0.95,
        summary="Invoice from Acme Corp for $500.",
        key_entities=["Acme Corp"],
        dates=["2026-01-15"],
        amounts=["$500.00"],
        missing_fields=["Due Date"],
    )
    client = _FakeClient(generate_result=SimpleNamespace(parsed=parsed, text=""))
    res = analyze_document("Invoice from Acme Corp dated 2026-01-15 for $500.00", "inv.pdf", client)
    assert res.doc_type == "Invoice"
    assert res.missing_fields == ["Due Date"]


def test_run_audit_agent() -> None:
    client = _FakeClient(generate_result=SimpleNamespace(text="## Audit Report\n- Missing Due Date"))
    report = run_audit_agent({"inv.pdf": {"doc_type": "Invoice", "missing_fields": ["Due Date"]}}, client)
    assert "Audit Report" in report


def test_generate_with_fallback_recovers_from_404() -> None:
    from core import llm

    llm._cached_working_model = None
    calls: list[str] = []

    def _mock_generate(model: str, contents, config=None):
        calls.append(model)
        if model == "gemini-3.5-flash-lite":
            raise RuntimeError("404 NOT_FOUND: model no longer available")
        return SimpleNamespace(text="ok")

    client = _FakeClient(generate_result=_mock_generate)
    res = llm.generate_with_fallback(client=client, contents="hello")
    assert res.text == "ok"
    assert calls == ["gemini-3.5-flash-lite", "gemini-3.5-flash"]

    # Subsequent call uses cached working model directly
    calls.clear()
    res2 = llm.generate_with_fallback(client=client, contents="hello again")
    assert res2.text == "ok"
    assert calls == ["gemini-3.5-flash"]


def test_generate_with_fallback_recovers_from_503() -> None:
    from core import llm

    llm._cached_working_model = "gemini-3.5-flash-lite"
    calls: list[str] = []

    def _mock_generate(model: str, contents, config=None):
        calls.append(model)
        if model == "gemini-3.5-flash-lite":
            raise RuntimeError("503 UNAVAILABLE: This model is currently experiencing high demand.")
        return SimpleNamespace(text="recovered")

    client = _FakeClient(generate_result=_mock_generate)
    res = llm.generate_with_fallback(client=client, contents="hello")
    assert res.text == "recovered"
    assert calls == ["gemini-3.5-flash-lite", "gemini-3.5-flash"]


def test_run_audit_matrix() -> None:
    expected = AuditReport(
        executive_summary="Total amount mismatch between invoice and contract.",
        discrepancies=[
            AuditDiscrepancy(
                field="Total Amount",
                doc_a="inv.pdf",
                value_a="$500",
                doc_b="contract.docx",
                value_b="$600",
                severity="High",
            )
        ],
        action_items=["Verify final approved amount with vendor."],
    )
    client = _FakeClient(generate_result=SimpleNamespace(parsed=expected, text=""))
    report = run_audit_matrix({"inv.pdf": {}, "contract.docx": {}}, client)
    assert len(report.discrepancies) == 1
    assert report.discrepancies[0].severity == "High"


def test_source_filter_and_persona_chat_memory() -> None:
    expected = GroundedAnswer(
        answer="Scoped answer.",
        is_grounded=True,
        citations=[Citation(source_file="b.pdf", page_number=1, snippet="Beta")],
        follow_up_questions=["What is next?"],
    )
    client = _FakeClient(generate_result=SimpleNamespace(parsed=expected, text=""))
    engine = VectorEngine(client, chunk_size=100, overlap=10)
    engine.chunk_pages(
        [
            {"source_file": "a.pdf", "page_number": 1, "text": "Alpha invoice $100"},
            {"source_file": "b.pdf", "page_number": 1, "text": "Beta contract $200"},
        ]
    )
    engine.build_index()

    scoped = engine.retrieve("invoice", top_k=5, source_filter="b.pdf")
    assert all(c.source_file == "b.pdf" for c in scoped)

    ans = engine.query(
        "What about the total?",
        persona="Finance Auditor",
        chat_history=[{"question": "Check Beta", "answer": "Beta contract"}],
        source_filter="b.pdf",
    )
    assert ans.follow_up_questions == ["What is next?"]


def test_studio_custom_extract_and_pii_redactor() -> None:
    client = _FakeClient(generate_result=SimpleNamespace(text="### TL;DR\nAll clear."))
    brief = generate_studio_artifact({"doc.pdf": "Sample text"}, "Executive Brief", client)
    assert "TL;DR" in brief

    row_obj = SimpleNamespace(
        parsed=SimpleNamespace(fields=[ExtractedField(key="Vendor", value="Acme")]),
        text="",
    )
    rows = extract_custom_fields({"inv.pdf": "Vendor: Acme"}, ["Vendor", "Total"], _FakeClient(generate_result=row_obj))
    assert rows == [{"Document": "inv.pdf", "Vendor": "Acme", "Total": "Not Found"}]

    redacted, counts = scan_and_redact_pii("Email: a@b.com Phone: 555-123-4567")
    assert "[REDACTED_EMAIL]" in redacted
    assert "[REDACTED_PHONE]" in redacted
    assert counts == {"Email": 1, "Phone": 1}

