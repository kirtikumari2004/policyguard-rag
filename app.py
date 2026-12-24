from fastapi import FastAPI
from pydantic import BaseModel
from src.retrieve import HybridRetriever
from src.pipeline import run_policyguard
from src.generate import ComplianceAnswer

app = FastAPI(
    title="PolicyGuard RAG API",
    description="Citation-enforced financial regulatory compliance engine",
    version="1.0.0",
)

# Load indexes and cross-encoder reranker once at startup for calibrated refusal gating
retriever = HybridRetriever(use_reranker=True)


class QueryRequest(BaseModel):
    query: str
    top_n: int = 8


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/query", response_model=ComplianceAnswer)
def query_compliance(req: QueryRequest):
    return run_policyguard(req.query, retriever=retriever, top_n=req.top_n)