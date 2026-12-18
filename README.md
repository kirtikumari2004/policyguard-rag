## Retrieval Ablation Benchmark (ObliQA, n = 30, Docs 1–3)

| Retrieval Method | Recall@5 | MRR | Avg Latency (ms) |
| :--- | :---: | :---: | :---: |
| Vector Only (ChromaDB) | 0.267 | 0.167 | 55.4 |
| **Hybrid (BM25 + Vector + RRF)** | **0.350** | **0.248** | **56.5** |
| Hybrid + Cross-Encoder Reranker | 0.267 | 0.244 | 7573.0 |

**Key takeaway:** Hybrid (BM25 + Vector + RRF) improved Recall@5 by 31% and MRR by 48% over vector-only retrieval at ~1.1 ms added latency, so it is set as the default production retriever in `app.py`.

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