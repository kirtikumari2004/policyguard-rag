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

# Load indexes once at startup (defaulting to fast Hybrid RRF from our benchmark)
retriever = HybridRetriever(use_reranker=False)


class QueryRequest(BaseModel):
    query: str
    top_n: int = 5


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/query", response_model=ComplianceAnswer)
def query_compliance(req: QueryRequest):
    return run_policyguard(req.query, retriever=retriever, top_n=req.top_n)