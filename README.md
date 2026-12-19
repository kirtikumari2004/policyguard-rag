## Live Demo (Streamlit UI)

### Grounded Answer with Verified Citations
![Grounded Answer](assets/ui_grounded.png)

### Refusal Gate (Out-of-Scope Query)
![Refusal Gate](assets/ui_refusal.png)
## Evaluation & Failure Analysis


## Evaluation & Failure Analysis

### 1. Retrieval Benchmark (100 Queries, Docs 1–15)
Evaluated on **100 ground-truth questions** from ObliQA (`data/obliQA_test.json`) across **15 ADGM regulatory documents** (**7,969 passages**, **506,780 words**).

| Retrieval Method | Recall@5 | MRR | p50 (ms) | p95 (ms) |
| :--- | :---: | :---: | :---: | :---: |
| Vector Only (ChromaDB, `bge-small-en-v1.5`) | 0.227 | 0.191 | 20.9 | 30.1 |
| Hybrid (BM25 + Vector + RRF) | 0.482 | 0.340 | 67.1 | 85.3 |
| Hybrid + `bge-reranker-base` (k=20) | 0.497 | **0.500** | 9511.9 | 13557.8 |
| Hybrid + `ms-marco-MiniLM-L-6-v2` (k=30, stage1=50) | **0.507** | 0.469 | **1528.2** | **2542.6** |

#### Key Retrieval Findings
- **Hybrid + RRF more than doubled Recall@5** (`0.227 → 0.482`, **+112%**) over dense vector search alone for only ~46 ms of extra latency.
- **Latency vs. precision tradeoff:** Switching from `bge-reranker-base` to `ms-marco-MiniLM-L-6-v2` while widening Stage-1 recall (`stage1_k=50`, `top_k_candidates=30`) cut CPU **p50 latency by 6.2×** (`9.5 s → 1.5 s`) and improved Recall@5 (`0.497 → 0.507`), trading off `0.031` MRR.
- **Observed failure modes (53/100 imperfect):** Cross-document distractors (overlapping ADGM boilerplate in Doc 13 crowding out Docs 3 and 6) and sibling passage misses (landing in the right section, e.g. `10:2.11.7`, instead of the exact clause `10:2.11.1`).

---

### 2. End-to-End Generation & Citation Verification
Evaluated with `evals/run_eval.py` (`USE_RERANKER = False`) against **20 in-scope ObliQA queries** (Docs 1–15) and **20 out-of-scope queries** (taxes, auto loans, traffic laws, US SEC rules, medical, trivia, etc.).

| Metric | Unweighted RRF (`1.0 / 1.0`) | Weighted RRF (`1.0 / 1.5`) + Regex/Stopword BM25 |
| :--- | :---: | :---: |
| Grounded Answers Returned | 4 / 20 | 4 / 20 |
| Structured Schema Validity (First Try) | 100.0% | 100.0% |
| Citation Verification Pass Rate (Grounded) | 100.0% | 100.0% |
| Out-of-Scope Refusal Rate (20 queries) | 100.0% | 100.0% |
| End-to-End p50 / p95 Latency (LLM calls) | 863 / 1627 ms | **722 / 1618 ms** |

#### Verification & Safety Notes
- **Deterministic quote guard in action:** On a record-keeping query (*retention of original documents or certified copies*), the LLM returned a paraphrased quote for `Doc 1, Passage 8.3.2.Guidance on CDD.6.` — `verify_citations()` caught the mismatch, dropped the citation, and automatically flipped the response to `insufficient_evidence: true`.
- **Fast-rebuild BM25 pipeline:** Added regex/stopword tokenization and a `--bm25-only` flag in `src/ingest.py` to rebuild `bm25_index.pkl` in seconds without re-embedding ChromaDB.
- **Known tuning item:** Because weighted RRF (`1.0 / 1.5`) shifts raw RRF scores upward, `min_rrf_score` in `prompts/v1.yaml` can be raised from `0.015` to `0.022–0.025` so obvious out-of-scope queries are stopped at the fast gate before invoking the LLM.



## Architecture

## Architecture

```mermaid
flowchart LR
    U["User / Streamlit UI"] --> API["FastAPI: POST /query"]
    API --> RET["Hybrid Retriever<br/>BM25 + ChromaDB + RRF"]
    RET --> GATE{"Refusal Gate<br/>score >= threshold?"}
    GATE -- No --> REF["Structured Refusal<br/>insufficient_evidence: true"]
    GATE -- Yes --> LLM["Gemini API<br/>YAML prompt + Pydantic JSON"]
    LLM --> OUT["Cited ComplianceAnswer<br/>document_id, passage_id, quote"]
    API -. "Tracing & Latency" .-> LF["Langfuse Observability"]
```

