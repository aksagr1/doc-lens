"""Document classification, structured metadata extraction, and cross-document audit agent."""

from __future__ import annotations

import json
import re
from typing import Any

from google.genai import types
from pydantic import BaseModel, Field

from core.llm import generate_with_fallback
from core.schemas import AuditReport, DocumentAnalysis, ExtractedField

MAX_DOC_CHARS_FOR_ANALYSIS = 30000


def analyze_document(full_text: str, filename: str, client: Any) -> DocumentAnalysis:
    """Classify a document, extract structured fields, and flag missing standard fields."""
    trimmed = full_text.strip()[:MAX_DOC_CHARS_FOR_ANALYSIS]
    if not trimmed:
        return DocumentAnalysis(
            doc_type="Unreadable / Empty",
            confidence=0.0,
            summary=f"No readable text could be extracted from {filename}.",
            missing_fields=["Document Text"],
        )

    prompt = (
        "You are Doc Lens, a precision document intelligence analyzer.\n"
        f"Analyze the following document named '{filename}'.\n"
        "Tasks:\n"
        "1. Classify doc_type (e.g., Invoice, Receipt, Contract, Resume, Bank Statement, "
        "Legal Notice, Research Paper, Medical Record, or Other) with a confidence score (0.0-1.0).\n"
        "2. Write a concise 2-3 sentence summary.\n"
        "3. Extract key_entities, dates, amounts, and domain-specific extracted_fields (key-value pairs).\n"
        "4. Identify missing_fields: standard fields expected for this doc_type that are absent or unclear "
        "(e.g., Invoice Number, Due Date, Tax/Subtotal, Signature, Effective Date). "
        "Return an empty list if all standard fields are present.\n\n"
        f"DOCUMENT TEXT:\n{trimmed}"
    )

    response = generate_with_fallback(
        client=client,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=DocumentAnalysis,
            temperature=0.1,
        ),
    )
    if response.parsed is not None:
        return response.parsed
    return DocumentAnalysis.model_validate_json(response.text)


def run_audit_agent(metadata: dict[str, Any], client: Any) -> str:
    """Run a cross-document consistency, completeness, and risk audit."""
    if not metadata:
        return "No document metadata available to audit."

    serialized = json.dumps(metadata, indent=2, ensure_ascii=False)
    prompt = (
        "You are Doc Lens AI Audit Agent. Review the extracted structured metadata across all "
        "uploaded documents and produce a crisp, actionable Markdown audit report.\n\n"
        "Check for:\n"
        "1. **Missing Critical Fields**: Summarize incomplete documents and what is missing.\n"
        "2. **Cross-Document Discrepancies**: Flag mismatched dates, amounts, vendor/entity names, "
        "or conflicting terms across documents.\n"
        "3. **Potential Duplicates or Overlaps**: Note documents that appear to represent the same "
        "transaction, invoice, or agreement.\n"
        "4. **Overall Risk & Action Items**: Provide a short prioritized checklist of next steps.\n\n"
        "Keep the report clear, factual, and grounded only in the metadata provided.\n\n"
        f"EXTRACTED METADATA:\n```json\n{serialized}\n```"
    )

    response = generate_with_fallback(
        client=client,
        contents=prompt,
        config=types.GenerateContentConfig(temperature=0.2),
    )
    return (response.text or "Audit completed with no output.").strip()


def run_audit_matrix(metadata: dict[str, Any], client: Any) -> AuditReport:
    """Produce a structured cross-document contradiction matrix and action checklist."""
    if not metadata:
        return AuditReport(
            executive_summary="No document metadata available to audit.",
            discrepancies=[],
            action_items=[],
        )

    serialized = json.dumps(metadata, indent=2, ensure_ascii=False)
    prompt = (
        "You are Doc Lens AI Audit Agent.\n"
        "Compare the structured metadata across all uploaded documents.\n"
        "Identify every cross-document contradiction, mismatch (dates, amounts, entity names, "
        "titles, terms), or duplicate overlap as structured discrepancies.\n"
        "Provide a concise executive_summary and prioritized action_items.\n\n"
        f"EXTRACTED METADATA:\n```json\n{serialized}\n```"
    )

    response = generate_with_fallback(
        client=client,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=AuditReport,
            temperature=0.1,
        ),
    )
    if response.parsed is not None:
        return response.parsed
    return AuditReport.model_validate_json(response.text)


class _CustomRow(BaseModel):
    fields: list[ExtractedField] = Field(default_factory=list)


def generate_studio_artifact(
    raw_texts: dict[str, str],
    mode: str,
    client: Any,
) -> str:
    """Generate NotebookLM-style Studio outputs: Auto-FAQ, Executive Brief, or Action Checklist."""
    if not raw_texts:
        return "Upload documents to generate Studio outputs."

    combined = "\n\n".join(
        f"=== {fname} ===\n{text[:8000]}" for fname, text in raw_texts.items()
    )[:MAX_DOC_CHARS_FOR_ANALYSIS]

    mode_prompts = {
        "Executive Brief": (
            "Create a crisp, high-signal Executive Brief in Markdown:\n"
            "- **TL;DR** (2 sentences)\n"
            "- **Key Findings** (4-6 bullets)\n"
            "- **Risks & Gaps**\n"
            "- **Recommended Next Steps**"
        ),
        "Auto-FAQ": (
            "Generate the Top 5 Most Important Questions & Answers grounded strictly in these documents. "
            "Format each as `### Q1: ...` followed by a concise cited answer."
        ),
        "Action Checklist": (
            "Extract all actionable tasks, deadlines, obligations, and follow-ups as a prioritized "
            "Markdown checklist (`- [ ] ...`) grouped by urgency."
        ),
    }
    instruction = mode_prompts.get(mode, mode_prompts["Executive Brief"])

    prompt = (
        f"You are Doc Lens Studio.\n{instruction}\n\n"
        f"DOCUMENTS:\n{combined}"
    )
    response = generate_with_fallback(
        client=client,
        contents=prompt,
        config=types.GenerateContentConfig(temperature=0.2),
    )
    return (response.text or "").strip()


def extract_custom_fields(
    raw_texts: dict[str, str],
    fields: list[str],
    client: Any,
) -> list[dict[str, str]]:
    """Extract a user-defined list of fields across every uploaded document for CSV export."""
    clean_fields = [f.strip() for f in fields if f.strip()]
    if not raw_texts or not clean_fields:
        return []

    rows: list[dict[str, str]] = []
    field_list_str = ", ".join(clean_fields)

    for fname, text in raw_texts.items():
        prompt = (
            "Extract ONLY the requested fields from this document. "
            "If a field is not present, set its value to 'Not Found'.\n"
            f"Requested fields: {field_list_str}\n\n"
            f"DOCUMENT ({fname}):\n{text[:15000]}"
        )
        response = generate_with_fallback(
            client=client,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=_CustomRow,
                temperature=0.0,
            ),
        )
        parsed = (
            response.parsed
            if response.parsed is not None
            else _CustomRow.model_validate_json(response.text)
        )
        row_map = {item.key.lower(): item.value for item in parsed.fields}
        row: dict[str, str] = {"Document": fname}
        for field_name in clean_fields:
            row[field_name] = row_map.get(field_name.lower(), "Not Found")
        rows.append(row)

    return rows


_PII_PATTERNS: list[tuple[str, re.Pattern[str], str]] = [
    ("Email", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "[REDACTED_EMAIL]"),
    ("Phone", re.compile(r"(?<!\w)(?:\+?\d{1,3}[-.\s]?)?(?:\(?\d{3}\)?[-.\s]?)\d{3}[-.\s]?\d{4}(?!\w)"), "[REDACTED_PHONE]"),
    ("SSN / Tax ID", re.compile(r"\b\d{3}-\d{2}-\d{4}\b"), "[REDACTED_SSN]"),
    ("Card / Account", re.compile(r"\b(?:\d{4}[-\s]?){3}\d{4}\b"), "[REDACTED_CARD]"),
    ("API Key / Token", re.compile(r"\b(?:AIza[0-9A-Za-z_-]{20,}|sk-[0-9A-Za-z]{20,})\b"), "[REDACTED_KEY]"),
]


def scan_and_redact_pii(text: str) -> tuple[str, dict[str, int]]:
    """Detect and redact common PII/secrets locally without external API calls."""
    redacted = text
    counts: dict[str, int] = {}
    for label, pattern, replacement in _PII_PATTERNS:
        redacted, n_hits = pattern.subn(replacement, redacted)
        if n_hits > 0:
            counts[label] = n_hits
    return redacted, counts
