<<<<<<< HEAD
# Doc Lens — Multimodal Document Intelligence Engine

Doc Lens is a multimodal document intelligence app built with **Streamlit**, **Google Gemini**, **Pydantic**, and **FAISS + BM25 Hybrid Search**. Upload PDFs, DOCX files, or scanned images to immediately ask citation-grounded questions, inspect structured JSON extractions, and detect cross-document contradictions.

## Architecture

```mermaid
flowchart LR
    U[Upload PDF / DOCX / Image] --> H[SHA-256 Deduplication]
    H --> I[Ingestion & Gemini Vision OCR]
    I --> C[Page-Aware Chunking]
    C --> V[FAISS Dense + BM25 Index]
    Q[User Question] --> RRF[Hybrid Search: FAISS + BM25 RRF]
    V --> RRF
    RRF --> LLM[Resilient Gemini Client: 404/503 Fallback]
    LLM --> A[Grounded Answer + Citations + Trace]
    I -.->|Lazy on Tab 2/3| S[Structured JSON + Contradiction Matrix]
```

## Key Engineering Features

- **Instant Upload-to-Q&A**: Uploading automatically parses/OCRs new files (with SHA-256 deduplication) and builds the hybrid index; heavy structured extraction runs lazily only when opening Audit tabs.
- **Hybrid Retrieval (FAISS + BM25 RRF)**: Combines dense Gemini embeddings (`faiss.IndexFlatIP`) with lexical BM25 scoring via Reciprocal Rank Fusion so both semantic queries and exact IDs/amounts match accurately.
- **Model-Resilient Gemini Client**: Automatic fallback and dynamic model discovery in `core/llm.py` recovers transparently from `404 NOT_FOUND` deprecations and `503 UNAVAILABLE` demand spikes.
- **Query Trace & Telemetry**: Displays active model, hybrid retrieval latency, LLM latency, and chunks used under every answer.
- **Cross-Document Contradiction Matrix**: Compares extracted metadata across documents and surfaces conflicting dates, amounts, or terms in a structured severity table.
- **Automated Testing & Retrieval Eval**: Includes offline `pytest` suite (`tests/test_core.py`), retrieval benchmark (`evals/run_eval.py`), and GitHub Actions CI (`.github/workflows/ci.yml`).

## Project Structure

```text
doc-lens/
├── app.py                         # Streamlit UI & session orchestration
├── requirements.txt               # Python dependencies
├── core/
│   ├── __init__.py
│   ├── llm.py                     # Resilient Gemini client (404/503 fallback + discovery)
│   ├── schemas.py                 # Pydantic models (Citations, Analysis, AuditReport, Trace)
│   ├── ingestion.py               # PDF, DOCX, and Image parsing + Vision OCR
│   ├── rag.py                     # Hybrid FAISS + BM25 RRF retrieval & grounded Q&A
│   └── agent.py                   # Classification, missing fields & contradiction matrix
├── evals/
│   └── run_eval.py                # Retrieval Hit@k evaluation benchmark
├── tests/
│   └── test_core.py               # Unit tests for ingestion, schemas, RAG, fallback & agent
├── .github/workflows/
│   └── ci.yml                     # Automated CI pipeline
└── .streamlit/
    └── secrets.toml.example       # Template for local Gemini API key
```

## Quickstart (Local)

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Configure your Gemini API key:**
   Copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and add your key:
   ```toml
   GEMINI_API_KEY = "your_actual_api_key_here"
   ```
   *(Never commit `.streamlit/secrets.toml` — it is already in `.gitignore`.)*

3. **Run the app:**
   ```bash
   streamlit run app.py
   ```

4. **Run tests & retrieval evals:**
   ```bash
   pytest -v
   python evals/run_eval.py
   ```

## Deploy to Streamlit Community Cloud

1. Push this repository to GitHub (`main` branch).
2. In Streamlit Community Cloud, select your `doc-lens` repo, branch `main`, and main file `app.py`.
3. Under **Advanced settings -> Secrets**, add:
   ```toml
   GEMINI_API_KEY = "your_actual_api_key_here"
   ```
4. Click **Deploy**.
=======
# doc-lens
a intelligent document sensing engine
>>>>>>> e5e2e6f5e0d0bcafa126a2bfedc815f7aa78062d
