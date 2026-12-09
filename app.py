"""Doc Lens — Multimodal Document Intelligence Suite (iLovePDF-Inspired Card & Icon UI)."""

import html
import json
import os
import re
from pathlib import Path

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from google import genai
from streamlit.errors import StreamlitSecretNotFoundError

from core.agent import (
    analyze_document,
    extract_custom_fields,
    generate_studio_artifact,
    run_audit_matrix,
    scan_and_redact_pii,
)
from core.ingestion import compute_file_hash, extract_text_from_file
from core.rag import VectorEngine

st.set_page_config(
    page_title="Doc Lens | AI Document Suite",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="collapsed",
)

PERSONAS = [
    "General Analyst",
    "Executive Brief",
    "Legal & Risk Reviewer",
    "Recruiter / HR Screener",
    "Finance Auditor",
]

# ---------------------------------------------------------------------------
# Color-Coded SVG Vector Icons (iLovePDF Style)
# ---------------------------------------------------------------------------
TOOLS = [
    {
        "id": "qa",
        "title": "Ask Doc Lens",
        "desc": "Ask natural-language questions across all documents with hybrid FAISS + BM25 citations.",
        "category": "Q&A & Search",
        "color": "#F25C3B",
        "bg": "#FFF1ED",
        "svg": '<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="white" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/></svg>',
    },
    {
        "id": "brief",
        "title": "Executive Brief",
        "desc": "Distill all uploaded files into a crisp TL;DR, key findings, risks, and next steps.",
        "category": "AI Studio",
        "color": "#6FB93B",
        "bg": "#F1F9EB",
        "svg": '<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="white" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/><line x1="16" y1="13" x2="8" y2="13"/><line x1="16" y1="17" x2="8" y2="17"/></svg>',
    },
    {
        "id": "faq",
        "title": "Auto-FAQ",
        "desc": "Automatically generate the top 5 grounded questions and answers from your workspace.",
        "category": "AI Studio",
        "color": "#3D75D6",
        "bg": "#EEF4FD",
        "svg": '<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="white" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><path d="M9.09 9a3 3 0 0 1 5.83 1c0 2-3 3-3 3"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>',
    },
    {
        "id": "checklist",
        "title": "Action Checklist",
        "desc": "Extract every deadline, obligation, and deliverable into a prioritized task list.",
        "category": "AI Studio",
        "color": "#F59E0B",
        "bg": "#FEF7E6",
        "svg": '<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="white" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><polyline points="9 11 12 14 22 4"/><path d="M21 12v7a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h11"/></svg>',
    },
    {
        "id": "gallery",
        "title": "Document Gallery",
        "desc": "View auto-classified document cards with entities, dates, amounts, and missing fields.",
        "category": "Extraction",
        "color": "#9B4D96",
        "bg": "#F8EEF7",
        "svg": '<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="white" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="3" width="7" height="7" rx="1"/><rect x="14" y="3" width="7" height="7" rx="1"/><rect x="14" y="14" width="7" height="7" rx="1"/><rect x="3" y="14" width="7" height="7" rx="1"/></svg>',
    },
    {
        "id": "csv",
        "title": "Custom CSV Extract",
        "desc": "Pull any custom fields across all uploaded documents into a clean downloadable CSV table.",
        "category": "Extraction",
        "color": "#279B5E",
        "bg": "#EAF7F0",
        "svg": '<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="white" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 3h18v18H3z"/><path d="M3 9h18"/><path d="M3 15h18"/><path d="M9 3v18"/></svg>',
    },
    {
        "id": "audit",
        "title": "Contradiction Audit",
        "desc": "Detect conflicting dates, amounts, or terms across multiple documents in a matrix.",
        "category": "Audit & Security",
        "color": "#E5322D",
        "bg": "#FDECEC",
        "svg": '<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="white" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>',
    },
    {
        "id": "pii",
        "title": "PII Redactor",
        "desc": "Scan extracted text for emails, phones, SSNs, cards, and keys with 1-click redaction.",
        "category": "Audit & Security",
        "color": "#0EA5E9",
        "bg": "#EAF6FD",
        "svg": '<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="white" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/></svg>',
    },
    {
        "id": "inspector",
        "title": "Source Inspector",
        "desc": "Browse OCR and extracted text page-by-page with instant keyword highlighting.",
        "category": "Q&A & Search",
        "color": "#6366F1",
        "bg": "#EEF0FE",
        "svg": '<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="white" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><circle cx="11" cy="11" r="8"/><line x1="21" y1="21" x2="16.65" y2="16.65"/></svg>',
    },
    {
        "id": "export",
        "title": "Export Workspace",
        "desc": "Download structured JSON metadata, Q&A transcripts, and audit reports in one click.",
        "category": "Extraction",
        "color": "#14B8A6",
        "bg": "#E9FAF7",
        "svg": '<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="white" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/></svg>',
    },
]

CATEGORIES = ["All", "Q&A & Search", "AI Studio", "Extraction", "Audit & Security"]

# ---------------------------------------------------------------------------
# iLovePDF-Inspired Clean SaaS CSS
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    .stApp {
        background:
            radial-gradient(circle at 8% 6%, rgba(229, 50, 45, 0.06) 0%, transparent 28%),
            radial-gradient(circle at 92% 10%, rgba(99, 102, 241, 0.06) 0%, transparent 28%),
            #F5F6FA;
    }

    section[data-testid="stSidebar"],
    [data-testid="stSidebarCollapsedControl"] {
        display: none !important;
    }

    /* Top Brand Bar */
    .dl-topbar {
        display: flex;
        align-items: center;
        justify-content: space-between;
        background: #FFFFFF;
        border: 1px solid #E6E8F0;
        border-radius: 14px;
        padding: 0.7rem 1.35rem;
        margin-bottom: 1.5rem;
        box-shadow: 0 2px 10px rgba(17, 24, 39, 0.03);
    }
    .dl-brand {
        font-size: 1.35rem;
        font-weight: 800;
        color: #1F2024;
        letter-spacing: -0.02em;
    }
    .dl-brand-heart {
        color: #E5322D;
    }
    .dl-top-meta {
        display: flex;
        align-items: center;
        gap: 0.65rem;
        flex-wrap: wrap;
    }
    .dl-top-pill {
        background: #F3F4F6;
        color: #374151;
        font-size: 0.78rem;
        font-weight: 600;
        padding: 0.3rem 0.75rem;
        border-radius: 999px;
    }
    .dl-top-cta {
        background: #E5322D;
        color: #FFFFFF;
        font-size: 0.78rem;
        font-weight: 700;
        padding: 0.32rem 0.85rem;
        border-radius: 8px;
    }

    /* Centered Headline */
    .dl-headline {
        text-align: center;
        max-width: 780px;
        margin: 0 auto 1.25rem auto;
    }
    .dl-headline h1 {
        font-size: 2.25rem;
        font-weight: 800;
        color: #2B2D33;
        letter-spacing: -0.03em;
        margin-bottom: 0.45rem;
        line-height: 1.2;
    }
    .dl-headline p {
        font-size: 1.02rem;
        color: #5C5F6A;
        line-height: 1.55;
        margin: 0;
    }

    /* Tool Card (iLovePDF style) */
    .dl-tool-card {
        background: #FFFFFF;
        border: 1px solid #E7E8EE;
        border-radius: 12px;
        padding: 1.15rem 1.15rem 0.9rem 1.15rem;
        min-height: 168px;
        box-shadow: 0 2px 8px rgba(17, 24, 39, 0.03);
        transition: all 0.16s ease;
        margin-bottom: 0.45rem;
    }
    .dl-tool-card:hover {
        border-color: #2B2D33;
        box-shadow: 0 8px 22px rgba(17, 24, 39, 0.08);
        transform: translateY(-2px);
    }
    .dl-tool-card-active {
        border: 2px solid #E5322D;
        box-shadow: 0 8px 24px rgba(229, 50, 45, 0.12);
    }
    .dl-icon-box {
        width: 44px;
        height: 44px;
        border-radius: 10px;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        margin-bottom: 0.75rem;
        box-shadow: 0 4px 10px rgba(0, 0, 0, 0.08);
    }
    .dl-tool-title {
        font-size: 1.03rem;
        font-weight: 700;
        color: #1F2024;
        margin-bottom: 0.35rem;
    }
    .dl-tool-desc {
        font-size: 0.82rem;
        color: #6B7280;
        line-height: 1.45;
    }

    /* Make the entire tile clickable by overlaying its sibling Streamlit button */
    div[data-testid="stElementContainer"]:has(.dl-tool-card) + div[data-testid="stElementContainer"] {
        margin-top: -176px !important;
        margin-bottom: 12px !important;
        position: relative;
        z-index: 10;
    }
    div[data-testid="stElementContainer"]:has(.dl-tool-card) + div[data-testid="stElementContainer"] button {
        height: 168px !important;
        width: 100% !important;
        opacity: 0 !important;
        cursor: pointer !important;
        border-radius: 12px !important;
        margin: 0 !important;
        padding: 0 !important;
    }
    div[data-testid="stElementContainer"]:has(+ div[data-testid="stElementContainer"] button:hover) .dl-tool-card {
        border-color: #2B2D33;
        box-shadow: 0 8px 22px rgba(17, 24, 39, 0.08);
        transform: translateY(-2px);
    }

    /* Workspace Panel */
    .dl-panel {
        background: #FFFFFF;
        border: 1px solid #E6E8F0;
        border-radius: 16px;
        padding: 1.4rem 1.5rem;
        margin-top: 1rem;
        box-shadow: 0 4px 18px rgba(17, 24, 39, 0.04);
    }
    .dl-pill {
        display: inline-block;
        padding: 0.22rem 0.65rem;
        border-radius: 999px;
        font-size: 0.74rem;
        font-weight: 600;
        margin: 0.15rem 0.25rem 0.15rem 0;
    }
    .dl-pill-rose { background: #FEE2E2; color: #B91C1C; }
    .dl-pill-indigo { background: #E0E7FF; color: #3730A3; }
    .dl-pill-emerald { background: #D1FAE5; color: #065F46; }
    .dl-pill-amber { background: #FEF3C7; color: #92400E; }
    .dl-pill-slate { background: #F3F4F6; color: #374151; }

    .dl-citation {
        background: #FAFAFC;
        border: 1px solid #E5E7EB;
        border-left: 4px solid #E5322D;
        border-radius: 10px;
        padding: 0.8rem 1rem;
        margin-bottom: 0.6rem;
        font-size: 0.86rem;
        color: #1F2937;
    }
    .dl-citation-meta {
        font-size: 0.75rem;
        font-weight: 700;
        color: #E5322D;
        margin-bottom: 0.25rem;
    }

    .stButton > button {
        border-radius: 999px !important;
        font-weight: 600 !important;
    }
    mark {
        background-color: #FDE68A;
        color: #111827;
        padding: 0.05rem 0.25rem;
        border-radius: 4px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _get_api_key() -> str | None:
    """Resolve GEMINI_API_KEY safely from Streamlit secrets, env vars, or sidebar."""
    try:
        secret_key = st.secrets.get("GEMINI_API_KEY")
    except StreamlitSecretNotFoundError:
        secret_key = None

    api_key = secret_key or os.getenv("GEMINI_API_KEY")
    if not api_key:
        api_key = st.text_input("Enter Gemini API Key", type="password")
    return api_key or None


api_key = _get_api_key()
if not api_key:
    st.warning(
        "Add `GEMINI_API_KEY` in `.streamlit/secrets.toml`, environment variables, or the input above to start."
    )
    st.stop()

client = genai.Client(api_key=api_key)

# Session State initialization
defaults: dict[str, object] = {
    "hashes": {},
    "raw_texts": {},
    "pages_by_file": {},
    "metadata": {},
    "audit_report": None,
    "chat_history": [],
    "pending_question": None,
    "studio_output": "",
    "studio_mode": "",
    "custom_table": None,
    "active_category": "All",
    "active_tool": "qa",
    "scroll_to_workspace": False,
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

if "vector_engine" not in st.session_state:
    st.session_state.vector_engine = VectorEngine(client)
else:
    st.session_state.vector_engine.client = client


def _ensure_metadata_analyzed() -> None:
    """Lazily run structured analysis only for documents not yet analyzed."""
    pending = [
        (fname, text)
        for fname, text in st.session_state.raw_texts.items()
        if fname not in st.session_state.metadata
    ]
    if not pending:
        return
    with st.spinner(f"Analyzing {len(pending)} document(s)..."):
        for fname, text in pending:
            try:
                st.session_state.metadata[fname] = analyze_document(
                    text, fname, client
                ).model_dump()
            except Exception as exc:  # noqa: BLE001
                st.error(f"Failed to analyze **{fname}**: {exc}")


def _run_question(question: str, persona: str, source_filter: str) -> None:
    """Execute a hybrid RAG query with persona + chat memory and append to history."""
    with st.spinner("Running Hybrid Search (FAISS + BM25) & verifying citations..."):
        try:
            res = st.session_state.vector_engine.query(
                question=question,
                persona=persona,
                chat_history=st.session_state.chat_history,
                source_filter=source_filter,
            )
            trace = getattr(st.session_state.vector_engine, "last_trace", None)
            st.session_state.chat_history.append(
                {
                    "question": question,
                    "persona": persona,
                    "scope": source_filter,
                    "answer": res.answer,
                    "is_grounded": res.is_grounded,
                    "citations": [c.model_dump() for c in res.citations],
                    "follow_ups": res.follow_up_questions,
                    "trace": trace.model_dump() if trace else None,
                }
            )
        except Exception as exc:  # noqa: BLE001
            st.error(f"Query failed: {exc}")


# ---------------------------------------------------------------------------
# Top Navbar + Headline + Top Control Bar (No Sidebar)
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="dl-headline" style="margin-top:0.25rem;">
        <h1>Every AI tool you need to understand your documents in one place</h1>
        <p>Upload your files below, choose an AI lens, and click any tool card to ask questions, generate briefs, extract CSVs, or audit.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

ctrl_upload, ctrl_persona, ctrl_scope, ctrl_reset = st.columns([2.2, 1.1, 1.1, 0.8], gap="medium")

with ctrl_upload:
    uploaded_files = st.file_uploader(
        "📂 Upload PDF, DOCX, or Scanned Images (auto-indexed)",
        type=["pdf", "docx", "png", "jpg", "jpeg"],
        accept_multiple_files=True,
    )

if uploaded_files:
    new_files = []
    for f in uploaded_files:
        f_hash = compute_file_hash(f.getvalue())
        if f_hash in st.session_state.hashes:
            if st.session_state.hashes[f_hash] != f.name:
                st.warning(
                    f"Duplicate skipped: **{f.name}** matches `{st.session_state.hashes[f_hash]}`"
                )
            continue
        new_files.append((f, f_hash))

    if new_files:
        with st.spinner("Indexing document(s)..."):
            processed_count = 0
            for f, f_hash in new_files:
                try:
                    pages = extract_text_from_file(f, client)
                    full_text = "\n".join([p["text"] for p in pages])

                    st.session_state.hashes[f_hash] = f.name
                    st.session_state.pages_by_file[f.name] = pages
                    st.session_state.raw_texts[f.name] = full_text
                    st.session_state.vector_engine.chunk_pages(pages)
                    processed_count += 1
                except Exception as exc:  # noqa: BLE001
                    st.error(f"Failed to process **{f.name}**: {exc}")

            if processed_count > 0:
                try:
                    st.session_state.vector_engine.build_index()
                    st.success(f"Ready! Indexed {processed_count} document(s).")
                except Exception as exc:  # noqa: BLE001
                    st.error(f"Indexing failed: {exc}")

with ctrl_persona:
    active_persona = st.selectbox("🧠 AI Persona", PERSONAS, index=0)

with ctrl_scope:
    scope_options = ["All Documents"] + list(st.session_state.raw_texts.keys())
    active_scope = st.selectbox("🔎 Search Scope", scope_options, index=0)

with ctrl_reset:
    st.markdown("<div style='height:1.75rem;'></div>", unsafe_allow_html=True)
    if st.button("Reset Workspace", use_container_width=True):
        st.session_state.vector_engine = VectorEngine(client)
        for k, v in defaults.items():
            st.session_state[k] = [] if isinstance(v, list) else ({} if isinstance(v, dict) else v)
        st.rerun()

st.markdown(
    f"""
    <div class="dl-topbar">
        <div class="dl-brand">DOC <span class="dl-brand-heart">♦</span> LENS</div>
        <div class="dl-top-meta">
            <span class="dl-top-pill">📄 {len(st.session_state.raw_texts)} Docs</span>
            <span class="dl-top-pill">🧩 {len(st.session_state.vector_engine.chunks)} Chunks</span>
            <span class="dl-top-pill">🧠 {html.escape(active_persona)}</span>
            <span class="dl-top-cta">Hybrid RAG Ready</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Category Filter Pills
cat_cols = st.columns(len(CATEGORIES))
for idx, cat in enumerate(CATEGORIES):
    is_sel = st.session_state.active_category == cat
    if cat_cols[idx].button(
        cat,
        key=f"cat_{cat}",
        type="primary" if is_sel else "secondary",
        use_container_width=True,
    ):
        st.session_state.active_category = cat
        st.rerun()

# 5-Column Tool Card Grid (iLovePDF Style)
visible_tools = [
    t
    for t in TOOLS
    if st.session_state.active_category == "All"
    or t["category"] == st.session_state.active_category
]

for row_start in range(0, len(visible_tools), 5):
    row_tools = visible_tools[row_start : row_start + 5]
    cols = st.columns(5, gap="small")
    for col_idx, tool in enumerate(row_tools):
        with cols[col_idx]:
            active_cls = " dl-tool-card-active" if st.session_state.active_tool == tool["id"] else ""
            st.markdown(
                f"""
                <div class="dl-tool-card{active_cls}">
                    <div class="dl-icon-box" style="background:{tool['color']};">{tool['svg']}</div>
                    <div class="dl-tool-title">{tool['title']}</div>
                    <div class="dl-tool-desc">{tool['desc']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if st.button(
                tool["title"],
                key=f"open_{tool['id']}",
                use_container_width=True,
            ):
                st.session_state.active_tool = tool["id"]
                st.session_state.scroll_to_workspace = True
                st.rerun()

# ---------------------------------------------------------------------------
# Active Tool Workspace
# ---------------------------------------------------------------------------
st.markdown('<div id="dl-workspace"></div>', unsafe_allow_html=True)
if st.session_state.scroll_to_workspace:
    st.session_state.scroll_to_workspace = False
    components.html(
        """
        <script>
        const el = window.parent.document.getElementById('dl-workspace');
        if (el) { el.scrollIntoView({ behavior: 'smooth', block: 'start' }); }
        </script>
        """,
        height=0,
    )

st.markdown("---")
active_tool = st.session_state.active_tool
tool_meta = next((t for t in TOOLS if t["id"] == active_tool), TOOLS[0])
st.markdown(
    f"### <span style='color:{tool_meta['color']};'>●</span> {tool_meta['title']}",
    unsafe_allow_html=True,
)

# 1. Ask Doc Lens (Conversational Q&A)
if active_tool == "qa":
    if not st.session_state.raw_texts:
        st.info("Upload one or more documents in the left sidebar to start asking questions.")
    else:
        quick_prompts = [
            "Summarize the key takeaways across all documents",
            "List all important dates, deadlines, and amounts",
            "What key entities or skills are highlighted?",
            "Flag any missing details, risks, or unclear terms",
        ]
        p_cols = st.columns(len(quick_prompts))
        for idx, qp in enumerate(quick_prompts):
            if p_cols[idx].button(qp, key=f"qp_{idx}", use_container_width=True):
                st.session_state.pending_question = qp

        for turn_idx, turn in enumerate(st.session_state.chat_history):
            with st.chat_message("user"):
                st.write(turn["question"])
            with st.chat_message("assistant"):
                st.markdown(turn["answer"])
                badge_col = (
                    '<span class="dl-pill dl-pill-emerald">✓ Grounded in Sources</span>'
                    if turn["is_grounded"]
                    else '<span class="dl-pill dl-pill-amber">⚠ Limited Evidence</span>'
                )
                persona_pill = f'<span class="dl-pill dl-pill-indigo">🧠 {html.escape(turn.get("persona", "General Analyst"))}</span>'
                scope_pill = f'<span class="dl-pill dl-pill-slate">📂 {html.escape(turn.get("scope", "All Documents"))}</span>'
                st.markdown(f"{badge_col}{persona_pill}{scope_pill}", unsafe_allow_html=True)

                if turn["citations"]:
                    c_cols = st.columns(min(len(turn["citations"]), 2))
                    for c_i, c in enumerate(turn["citations"]):
                        with c_cols[c_i % 2]:
                            st.markdown(
                                f"""
                                <div class="dl-citation">
                                    <div class="dl-citation-meta">📄 {html.escape(c['source_file'])} · Page {c['page_number']}</div>
                                    <div>“{html.escape(c['snippet'])}”</div>
                                </div>
                                """,
                                unsafe_allow_html=True,
                            )

                if turn_idx == len(st.session_state.chat_history) - 1 and turn.get("follow_ups"):
                    st.caption("Suggested follow-ups:")
                    f_cols = st.columns(len(turn["follow_ups"]))
                    for f_i, fq in enumerate(turn["follow_ups"]):
                        if f_cols[f_i].button(fq, key=f"fu_{turn_idx}_{f_i}", use_container_width=True):
                            st.session_state.pending_question = fq

                trace = turn.get("trace")
                if trace:
                    with st.expander("⚡ Query Trace & Telemetry"):
                        t1, t2, t3, t4 = st.columns(4)
                        t1.metric("Model", trace["model_used"])
                        t2.metric("Hybrid Retrieval", f"{trace['retrieval_ms']:.0f} ms")
                        t3.metric("LLM Latency", f"{trace['llm_ms']:.0f} ms")
                        t4.metric("Chunks Used", f"{trace['chunks_used']}/{trace['chunks_searched']}")

        user_q = st.chat_input("Ask a question or follow-up across your documents...")
        active_q = user_q or st.session_state.pending_question
        if active_q:
            st.session_state.pending_question = None
            _run_question(active_q, active_persona, active_scope)
            st.rerun()

# 2. Studio Generators (Executive Brief / Auto-FAQ / Action Checklist)
elif active_tool in ("brief", "faq", "checklist"):
    mode_map = {
        "brief": "Executive Brief",
        "faq": "Auto-FAQ",
        "checklist": "Action Checklist",
    }
    mode = mode_map[active_tool]
    if not st.session_state.raw_texts:
        st.info(f"Upload documents above to automatically generate your {mode}.")
    else:
        if st.session_state.studio_mode != mode or not st.session_state.studio_output:
            with st.spinner(f"Generating {mode}..."):
                try:
                    st.session_state.studio_output = generate_studio_artifact(
                        st.session_state.raw_texts, mode, client
                    )
                    st.session_state.studio_mode = mode
                except Exception as exc:  # noqa: BLE001
                    st.error(f"Studio generation failed: {exc}")

        if st.session_state.studio_output and st.session_state.studio_mode == mode:
            st.markdown(st.session_state.studio_output)
            c_dl, c_re = st.columns([1, 1])
            c_dl.download_button(
                label=f"Download {mode} (.md)",
                data=st.session_state.studio_output,
                file_name=f"doc_lens_{active_tool}.md",
                mime="text/markdown",
            )
            if c_re.button(f"Regenerate {mode}", key=f"regen_{active_tool}"):
                st.session_state.studio_output = ""
                st.rerun()

# 3. Document Gallery
elif active_tool == "gallery":
    if not st.session_state.raw_texts:
        st.info("Upload documents to view structured extraction cards.")
    else:
        _ensure_metadata_analyzed()
        cols = st.columns(2, gap="medium")
        for idx, (fname, meta) in enumerate(st.session_state.metadata.items()):
            with cols[idx % 2]:
                entities_html = "".join(
                    f'<span class="dl-pill dl-pill-indigo">{html.escape(e)}</span>'
                    for e in meta.get("key_entities", [])[:6]
                )
                dates_html = "".join(
                    f'<span class="dl-pill dl-pill-slate">📅 {html.escape(d)}</span>'
                    for d in meta.get("dates", [])[:4]
                )
                amounts_html = "".join(
                    f'<span class="dl-pill dl-pill-emerald">💵 {html.escape(a)}</span>'
                    for a in meta.get("amounts", [])[:4]
                )
                missing = meta.get("missing_fields", [])
                missing_html = (
                    "".join(
                        f'<span class="dl-pill dl-pill-amber">⚠ Missing: {html.escape(m)}</span>'
                        for m in missing
                    )
                    if missing
                    else '<span class="dl-pill dl-pill-emerald">✓ All Standard Fields Present</span>'
                )
                st.markdown(
                    f"""
                    <div class="dl-panel">
                        <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.5rem;">
                            <strong>📁 {html.escape(fname)}</strong>
                            <span class="dl-pill dl-pill-rose">{html.escape(meta['doc_type'])} · {meta['confidence']:.0%}</span>
                        </div>
                        <p style="color:#4B5563;font-size:0.9rem;">{html.escape(meta.get('summary', ''))}</p>
                        <div>{missing_html}</div>
                        <div style="margin-top:0.4rem;">{entities_html}{dates_html}{amounts_html}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                with st.expander(f"View JSON — {fname}"):
                    st.json(meta)

# 4. Custom CSV Extractor
elif active_tool == "csv":
    if not st.session_state.raw_texts:
        st.info("Upload documents above to extract custom fields into a CSV table.")
    else:
        fields_input = st.text_input(
            "Comma-separated fields to extract across all documents:",
            value="Candidate or Vendor, Email, Total or Salary, Key Skills or Terms, Date",
        )
        if st.session_state.custom_table is None or st.button("Re-Extract Table", type="primary"):
            with st.spinner("Extracting custom fields..."):
                try:
                    rows = extract_custom_fields(
                        st.session_state.raw_texts, fields_input.split(","), client
                    )
                    st.session_state.custom_table = pd.DataFrame(rows)
                except Exception as exc:  # noqa: BLE001
                    st.error(f"Custom extraction failed: {exc}")

        if st.session_state.custom_table is not None:
            st.dataframe(st.session_state.custom_table, use_container_width=True, hide_index=True)
            st.download_button(
                "Download CSV",
                data=st.session_state.custom_table.to_csv(index=False),
                file_name="doc_lens_custom_extract.csv",
                mime="text/csv",
            )

# 5. Contradiction Audit
elif active_tool == "audit":
    if not st.session_state.raw_texts:
        st.info("Upload documents above before running the cross-document audit.")
    else:
        if st.session_state.audit_report is None or st.button("Re-Run Contradiction Audit", type="primary"):
            _ensure_metadata_analyzed()
            if st.session_state.metadata:
                with st.spinner("Analyzing cross-document consistency..."):
                    try:
                        st.session_state.audit_report = run_audit_matrix(
                            st.session_state.metadata, client
                        )
                    except Exception as exc:  # noqa: BLE001
                        st.error(f"Audit failed: {exc}")

        report = st.session_state.audit_report
        if report:
            st.info(report.executive_summary)
            if report.discrepancies:
                st.dataframe(
                    pd.DataFrame([d.model_dump() for d in report.discrepancies]),
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                st.success("No cross-document contradictions detected.")
            for item in report.action_items:
                st.markdown(f"- {item}")

# 6. PII Redactor & Source Inspector
elif active_tool in ("pii", "inspector"):
    if not st.session_state.pages_by_file:
        st.info("Upload documents to inspect extracted text and scan for PII.")
    else:
        f_col, s_col, pii_col = st.columns([1.2, 1.5, 0.8])
        selected_file = f_col.selectbox(
            "Select Document", list(st.session_state.pages_by_file.keys())
        )
        search_term = s_col.text_input("Highlight keyword or phrase:")
        redact_mode = pii_col.toggle("🛡️ Redact PII", value=(active_tool == "pii"))

        raw_doc = st.session_state.raw_texts.get(selected_file, "")
        redacted_full, pii_counts = scan_and_redact_pii(raw_doc)
        if pii_counts:
            summary_chips = " ".join(f"{k}: {v}" for k, v in pii_counts.items())
            st.warning(f"Sensitive PII detected in `{selected_file}` — {summary_chips}")
            if redact_mode:
                st.download_button(
                    "Download Redacted Document (.txt)",
                    data=redacted_full,
                    file_name=f"redacted_{Path(selected_file).stem}.txt",
                    mime="text/plain",
                )
        else:
            st.success(f"No common PII patterns detected in `{selected_file}`.")

        pages = st.session_state.pages_by_file.get(selected_file, [])
        for page in pages:
            page_text = page["text"]
            if redact_mode:
                page_text, _ = scan_and_redact_pii(page_text)
            escaped_text = html.escape(page_text)
            if search_term.strip():
                pattern = re.compile(re.escape(html.escape(search_term.strip())), re.IGNORECASE)
                escaped_text = pattern.sub(lambda m: f"<mark>{m.group(0)}</mark>", escaped_text)

            with st.expander(f"📄 {selected_file} — Page {page['page_number']}", expanded=len(pages) == 1):
                st.markdown(
                    f'<div class="dl-panel" style="white-space:pre-wrap;font-size:0.88rem;line-height:1.55;">{escaped_text}</div>',
                    unsafe_allow_html=True,
                )

# 7. Export Workspace
elif active_tool == "export":
    if not st.session_state.raw_texts:
        st.info("Upload documents to unlock workspace exports.")
    else:
        _ensure_metadata_analyzed()
        e1, e2 = st.columns(2)
        with e1:
            st.download_button(
                "Download Structured Metadata (.json)",
                data=json.dumps(st.session_state.metadata, indent=2, ensure_ascii=False),
                file_name="doc_lens_metadata.json",
                mime="application/json",
                use_container_width=True,
            )
        with e2:
            if st.session_state.chat_history:
                transcript = "\n\n".join(
                    f"### Q ({t.get('persona', 'Analyst')}): {t['question']}\n{t['answer']}"
                    for t in st.session_state.chat_history
                )
                st.download_button(
                    "Download Q&A Transcript (.md)",
                    data=transcript,
                    file_name="doc_lens_qa.md",
                    mime="text/markdown",
                    use_container_width=True,
                )
            else:
                st.caption("Ask a question first to export Q&A transcript.")
