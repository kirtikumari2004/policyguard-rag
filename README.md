## Evaluation & Failure Analysis

Evaluated on **100 ground-truth questions** from ObliQA (`data/obliQA_test.json`) across **15 ADGM regulatory documents** (**7,969 passages**, **506,780 words**).

| Retrieval Method | Recall@5 | MRR | p50 (ms) | p95 (ms) |
| :--- | :---: | :---: | :---: | :---: |
| Vector Only (ChromaDB, `bge-small-en-v1.5`) | 0.227 | 0.191 | 20.9 | 30.1 |
| Hybrid (BM25 + Vector + RRF) | 0.482 | 0.340 | 67.1 | 85.3 |
| Hybrid + `bge-reranker-base` (k=20) | 0.497 | **0.500** | 9511.9 | 13557.8 |
| Hybrid + `ms-marco-MiniLM-L-6-v2` (k=30, stage1=50) | **0.507** | 0.469 | **1528.2** | **2542.6** |

### Key Findings
- **Hybrid + RRF more than doubled Recall@5** (`0.227 → 0.482`, **+112%**) over dense vector search alone for only ~46 ms of extra latency, confirming that exact regulatory terminology matters.
- **Latency vs. precision tradeoff:** Switching from `bge-reranker-base` to `ms-marco-MiniLM-L-6-v2` while widening Stage-1 recall (`stage1_k=50`, `top_k_candidates=30`) cut CPU **p50 latency by 6.2×** (`9.5 s → 1.5 s`) and improved Recall@5 (`0.497 → 0.507`), trading off `0.031` MRR.
- **Observed failure modes (53/100 imperfect):**
  1. **Cross-document distractors:** Overlapping regulatory terms (`Authorised Person`, `Guidance`) cause Doc 13 to crowd out gold passages in Docs 3 and 6 (e.g., *mixed remittance*, *management of collateral*).
  2. **Sibling passage misses:** On queries like Shari'a Supervisory Board consultation, the retriever lands in the right rulebook section (`10:2.11.7`) but misses the exact gold clause (`10:2.11.1`).

## Architecture

```mermaid
flowchart LR
    U[User / Swagger UI] --> API[FastAPI: POST /query]
    API --> RET[Hybrid Retriever<br/>BM25 + ChromaDB + RRF]
    RET --> GATE{Refusal Gate<br/>score >= threshold?}
    GATE -- No --> REF[Structured Refusal<br/>insufficient_evidence: true]
    GATE -- Yes --> LLM[Gemini API<br/>YAML prompt + Pydantic JSON]
    LLM --> OUT[Cited ComplianceAnswer<br/>document_id, passage_id, quote]
    API -. Tracing & Latency .-> LF[Langfuse Observability]