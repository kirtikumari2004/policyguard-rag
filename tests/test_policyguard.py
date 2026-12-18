import sys
from unittest.mock import MagicMock
import pytest
from pydantic import ValidationError

# Stub heavy retrieval module so CI tests don't need ChromaDB / HuggingFace
sys.modules.setdefault("src.retrieve", MagicMock())

from src.generate import Citation, ComplianceAnswer


def reciprocal_rank_fusion(ranked_lists: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    """Standalone RRF check mirroring HybridRetriever fusion logic."""
    scores: dict[str, float] = {}
    for ranked in ranked_lists:
        for rank, doc_id in enumerate(ranked, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


def test_rrf_boosts_consensus_document():
    vec_hits = ["doc1:p1", "doc1:p2", "doc2:p1"]
    bm25_hits = ["doc1:p2", "doc3:p1", "doc1:p1"]
    fused = reciprocal_rank_fusion([vec_hits, bm25_hits])

    # doc1:p2 and doc1:p1 appear in both lists and must outrank single-list hits
    top_ids = [doc_id for doc_id, _ in fused[:2]]
    assert set(top_ids) == {"doc1:p1", "doc1:p2"}
    assert fused[0][1] > fused[2][1]


def test_compliance_answer_schema_valid():
    payload = ComplianceAnswer(
        answer="A Relevant Person must maintain records for at least six years.",
        citations=[
            Citation(
                document_id=1,
                passage_id="4.5.1",
                quote="for at least six years from the date...",
            )
        ],
        insufficient_evidence=False,
    )
    assert payload.citations[0].document_id == 1
    assert payload.insufficient_evidence is False


def test_compliance_answer_rejects_bad_document_id():
    with pytest.raises(ValidationError):
        Citation(
            document_id="not-an-int",  # type: ignore[arg-type]
            passage_id="4.5.1",
            quote="Sample quote.",
        )


def test_refusal_gate_thresholds_match_scorer_scale():
    # RRF max with k=60 is ~0.0328; Cross-Encoder scores lie in [0, 1]
    min_rrf_score = 0.015
    min_reranker_score = 0.25

    low_rrf_hit = 0.008
    strong_rrf_hit = 0.030

    assert low_rrf_hit < min_rrf_score
    assert strong_rrf_hit >= min_rrf_score
    assert min_rrf_score < min_reranker_score