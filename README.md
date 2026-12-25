# ObliCheck RAG

**Live Demo:** [https://oblicheck-rag.streamlit.app/]

A citation-enforced financial regulatory compliance assistant built over **7,969 ADGM regulatory passages** (ObliQA, Docs 1–15). It combines hybrid retrieval (BM25 + ChromaDB vector search), cross-encoder reranking, a calibrated refusal gate, Gemini structured generation, deterministic verbatim citation verification, and Langfuse observability.

---

## Live Demo (Streamlit UI)

### Grounded Answer with Verified Citations
![Grounded Answer](assets/ui_grounded.png)

### Refusal Gate (Out-of-Scope Query)
![Refusal Gate](assets/ui_refusal.png)

---

## Architecture

```mermaid
flowchart LR
    
    U["User"] --> UI["Streamlit UI"]
    U --> API["FastAPI: POST /query"]
    UI --> RET["Hybrid Retriever<br/>BM25 + ChromaDB + RRF"]
    API --> RET["Hybrid Retriever<br/>BM25 + ChromaDB + RRF"]
    RET --> RR["Cross-Encoder Reranker<br/>top_n = 8"]
    RR --> GATE{"Refusal Gate<br/>score >= -1.0?"}
    GATE -- No --> REF["Structured Refusal<br/>insufficient_evidence: true"]
    GATE -- Yes --> LLM["Gemini API<br/>YAML prompt + Pydantic JSON"]
    LLM --> VER["verify_citations()<br/>Verbatim Quote Check"]
    VER --> OUT["Cited ComplianceAnswer<br/>document_id, passage_id, quote"]
    API -. "Tracing & Latency" .-> LF["Langfuse Observability"]
```

---

## Key Features

- **Hybrid Retrieval + Reranking:** Combines lexical BM25 (`bm25_index.pkl`) and dense vector search (ChromaDB) via Reciprocal Rank Fusion (RRF), then reranks the top candidates with a cross-encoder (`use_reranker=True`, `top_n=8`).
- **Calibrated Refusal Gate:** Uses cross-encoder raw logits thresholded at `min_reranker_score: -1.0` to block **95% (19/20) of out-of-scope queries** *before* calling the LLM while blocking **0/20 valid in-scope queries at the gate** (end to end, 11/20 valid queries are still refused due to retrieval misses, LLM caution, or citation drops).
- **Deterministic Citation Verification:** Every answer runs through `verify_citations()` inside `src/pipeline.py`, matching cited quotes verbatim against the retrieved passages. Unretrieved citations or paraphrased quotes are dropped automatically; if no verified quote remains, the pipeline refuses with `insufficient_evidence=True`.
- **Structured Output & Observability:** Enforces a strict Pydantic `ComplianceAnswer` schema via the Google GenAI SDK (`gemini-3.5-flash-lite`) and traces retrieval, generation, and citation verification spans in **Langfuse**.
- **Production Interfaces:** Ships with both a **Streamlit UI** (`ui.py`) and a **FastAPI REST API** (`app.py`), containerized with Docker Compose.

---

## Evaluation & Benchmarks

Reproduced via `evals/run_eval.py` (20 ObliQA in-scope queries from Docs 1–15 + 20 out-of-scope queries) and `evals/calibrate_gate.py`.

### Retrieval & End-to-End Performance

| Metric | Hybrid RRF (`top_n=5`) | Hybrid + Reranker (`top_n=8`) |
| :--- | :---: | :---: |
| Retrieval Hit Rate | 40.0% (@5) | **65.0%** (@8) |
| Retrieval Recall | 0.400 (@5) | **0.625** (@8) |
| Retrieval MRR | 0.289 (@5) | **0.419** (@8) |
| Grounded Answers Returned | 6 / 20 | **9 / 20** |
| Structured Schema Validity (First Try) | 100.0% | **100.0%** |
| Citation Verification Pass Rate (Zero Drops) | 100.0% | **88.9%** |
| Out-of-Scope Refusal Rate (20 queries) | 100.0% | **100.0%** |
| End-to-End p50 / p95 Latency (LLM calls) | 1970 / 4891 ms | 4419 / 7242 ms |

*Notes:*
- *The table compares `top_n=5` against `top_n=8`, so part of the recall gain comes from retrieving more passages rather than the reranker alone.*
- *Grounded answers increased from 4 / 20 in the baseline run to 9 / 20 after three combined changes: allowing grounded partial answers in `prompts/v1.yaml`, enabling the cross-encoder reranker, and raising `top_n` from 5 to 8.*

### Refusal Gate Calibration (Cross-Encoder Raw Logits)

| Score Distribution | Min | Median | Max |
| :--- | :---: | :---: | :---: |
| **In-scope (20 queries)** | -0.75 | 2.88 | 6.97 |
| **Out-of-scope (20 queries)** | -11.28 | -9.02 | 0.19 |

| Threshold | In-Scope Gated (Gate Only) | Out-of-Scope Gated |
| :---: | :---: | :---: |
| -6.00 | 0 / 20 (0%) | 18 / 20 (90%) |
| -4.00 | 0 / 20 (0%) | 19 / 20 (95%) |
| -2.00 | 0 / 20 (0%) | 19 / 20 (95%) |
| **-1.00 (selected)** | **0 / 20 (0%)** | **19 / 20 (95%)** |
| 0.00 | 1 / 20 (5%) | 19 / 20 (95%) |
| 0.25 | 2 / 20 (10%) | 20 / 20 (100%) |

*Caveat: The `min_reranker_score: -1.0` threshold was calibrated and evaluated on the same 40 queries (20 in-scope, 20 out-of-scope). The single out-of-scope query scoring above `-1.00` (`0.19`) is caught by Gemini's refusal rule, keeping the end-to-end out-of-scope refusal rate at **100.0%**.*

---

## Project Structure

```text
ObliCheck-rag/
├── app.py                  # FastAPI backend (/health, /query)
├── ui.py                   # Streamlit frontend (default top_n=8, reranker enabled)
├── src/
│   ├── ingest.py           # Indexing pipeline (ChromaDB + BM25)
│   ├── retrieve.py         # HybridRetriever (BM25 + vector + RRF + cross-encoder)
│   ├── generate.py         # ComplianceAnswer schema, prompt loader, verify_citations()
│   └── pipeline.py         # End-to-end traced RAG pipeline with citation verification
├── prompts/
│   └── v1.yaml             # Versioned system prompt, model config, min_reranker_score
├── evals/
│   ├── run_eval.py         # Reproducible Recall/MRR, schema, citation & refusal eval
│   └── calibrate_gate.py   # Threshold sweep for cross-encoder refusal gate
├── assets/                 # UI screenshots
├── Dockerfile
└── docker-compose.yml      # Runs api (8000) and ui (8501) with read-only index mounts
```

---

## Local Setup

### 1. Environment Variables
Copy `.env.example` to `.env` and fill in your keys:
```env
GEMINI_API_KEY=your_gemini_api_key
LANGFUSE_PUBLIC_KEY=your_langfuse_public_key
LANGFUSE_SECRET_KEY=your_langfuse_secret_key
LANGFUSE_HOST=[https://cloud.langfuse.com](https://cloud.langfuse.com)
```

### 2. Run Locally (Python)
```powershell
.\.venv\Scripts\python.exe -m uvicorn app:app --reload --port 8000
.\.venv\Scripts\python.exe -m streamlit run ui.py
```

### 3. Run with Docker Compose
Both `api` and `ui` mount `./chroma_db` and `./bm25_index.pkl` as read-only volumes:
```bash
docker compose up --build
```
- **API:** `http://localhost:8000/docs`
- **UI:** `http://localhost:8501`

---

## Reproducing Benchmarks

```powershell
# Run full retrieval + generation + citation + refusal evaluation
.\.venv\Scripts\python.exe -m evals.run_eval

# Run cross-encoder refusal gate calibration sweep
.\.venv\Scripts\python.exe -m evals.calibrate_gate
```