"""Pydantic schemas for Doc Lens structured extraction and grounded Q&A."""

from pydantic import BaseModel, Field


class Citation(BaseModel):
    """A source citation pointing to a specific file and page."""

    source_file: str = Field(description="Filename of the cited source document.")
    page_number: int = Field(description="1-based page number where the evidence appears.")
    snippet: str = Field(description="Short verbatim or near-verbatim supporting excerpt.")


class GroundedAnswer(BaseModel):
    """Structured response for grounded RAG Q&A."""

    answer: str = Field(description="Clear answer grounded strictly in the retrieved context.")
    is_grounded: bool = Field(
        description="True if the answer is directly supported by the provided document excerpts."
    )
    citations: list[Citation] = Field(
        default_factory=list,
        description="List of citations supporting the answer.",
    )
    follow_up_questions: list[str] = Field(
        default_factory=list,
        description="2-3 concise, relevant follow-up questions the user might ask next.",
    )


class QueryTrace(BaseModel):
    """Execution telemetry for a single RAG query."""

    model_used: str = Field(default="unknown")
    retrieval_ms: float = Field(default=0.0)
    llm_ms: float = Field(default=0.0)
    total_ms: float = Field(default=0.0)
    chunks_searched: int = Field(default=0)
    chunks_used: int = Field(default=0)


class AuditDiscrepancy(BaseModel):
    """A cross-document conflict or inconsistency."""

    field: str = Field(description="Field or topic in conflict, e.g., 'Total Amount', 'End Date'.")
    doc_a: str = Field(description="First document filename.")
    value_a: str = Field(description="Value in first document.")
    doc_b: str = Field(description="Second document filename.")
    value_b: str = Field(description="Conflicting value in second document.")
    severity: str = Field(description="High, Medium, or Low.")


class AuditReport(BaseModel):
    """Structured cross-document audit output."""

    executive_summary: str = Field(description="Concise 2-3 sentence overall risk summary.")
    discrepancies: list[AuditDiscrepancy] = Field(default_factory=list)
    action_items: list[str] = Field(default_factory=list)


class ExtractedField(BaseModel):
    """A key-value pair extracted from a document."""

    key: str = Field(description="Field name, e.g., 'Vendor', 'Invoice Number', 'Total Amount'.")
    value: str = Field(description="Extracted value as a string.")


class DocumentAnalysis(BaseModel):
    """Structured classification, metadata extraction, and completeness check."""

    doc_type: str = Field(
        description=(
            "Document category such as Invoice, Receipt, Contract, Resume, "
            "Bank Statement, Legal Notice, Research Paper, Medical Record, or Other."
        )
    )
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description="Classification confidence score between 0.0 and 1.0.",
    )
    summary: str = Field(description="Concise 2-3 sentence summary of the document.")
    key_entities: list[str] = Field(
        default_factory=list,
        description="Organizations, people, or primary entities mentioned.",
    )
    dates: list[str] = Field(
        default_factory=list,
        description="Important dates found in the document (e.g., issue date, due date).",
    )
    amounts: list[str] = Field(
        default_factory=list,
        description="Monetary amounts or key numerical totals with currency/units.",
    )
    extracted_fields: list[ExtractedField] = Field(
        default_factory=list,
        description="Domain-specific structured key-value pairs extracted from the document.",
    )
    missing_fields: list[str] = Field(
        default_factory=list,
        description=(
            "Standard fields expected for this doc_type that are missing or illegible "
            "(e.g., 'Due Date' or 'Tax ID' on an Invoice). Empty list if all are present."
        ),
    )
