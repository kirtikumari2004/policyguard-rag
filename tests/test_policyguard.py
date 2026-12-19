import sys
from unittest.mock import MagicMock

import pytest
from pydantic import ValidationError

# Stub heavy retrieval module so CI tests don't need ChromaDB / HuggingFace
sys.modules.setdefault("src.retrieve", MagicMock())

from src.generate import (
    Citation,
    ComplianceAnswer,
    format_context,
    generate_answer,
    verify_citations,
)


def test_compliance_answer_schema_valid():
    payload = ComplianceAnswer(
        answer="A Relevant Person must maintain records for at least six years.",
        citations=[
            Citation(
                document_id=1,
                passage_id="4.5.1",
                quote="for at least six years from the date",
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


def test_verify_citations_keeps_exact_verbatim_quote():
    passages = [
        {
            "document_id": 1,
            "passage_id": "4.5.2",
            "text": "A Relevant Person must immediately provide to the Regulator a copy of the record.",
        }
    ]
    ans = ComplianceAnswer(
        answer="Must provide a copy immediately.",
        citations=[
            Citation(
                document_id=1,
                passage_id="4.5.2",
                quote="immediately provide to the Regulator a copy of the record",
            )
        ],
        insufficient_evidence=False,
    )
    cleaned, warnings = verify_citations(ans, passages)
    assert len(cleaned.citations) == 1
    assert cleaned.insufficient_evidence is False
    assert warnings == []


def test_verify_citations_drops_hallucinated_quote_and_forces_refusal():
    passages = [
        {
            "document_id": 1,
            "passage_id": "4.5.2",
            "text": "A Relevant Person must immediately provide to the Regulator a copy of the record.",
        }
    ]
    ans = ComplianceAnswer(
        answer="Records can be deleted after 1 year.",
        citations=[
            Citation(
                document_id=1,
                passage_id="4.5.2",
                quote="Records may be destroyed after 12 months.",
            )
        ],
        insufficient_evidence=False,
    )
    cleaned, warnings = verify_citations(ans, passages)
    assert cleaned.citations == []
    assert cleaned.insufficient_evidence is True
    assert len(warnings) == 1


def test_verify_citations_drops_unretrieved_passage():
    passages = [
        {
            "document_id": 1,
            "passage_id": "4.5.2",
            "text": "Some regulatory text.",
        }
    ]
    ans = ComplianceAnswer(
        answer="Claim from a passage that was never retrieved.",
        citations=[
            Citation(
                document_id=9,
                passage_id="9.9.9",
                quote="Some regulatory text.",
            )
        ],
        insufficient_evidence=False,
    )
    cleaned, warnings = verify_citations(ans, passages)
    assert cleaned.insufficient_evidence is True
    assert "Unretrieved citation dropped" in warnings[0]


def test_format_context_handles_both_key_styles():
    passages = [
        {"document_id": 1, "passage_id": "4.5.1", "score": 0.03, "text": "Text A"},
        {"DocumentID": 2, "PassageID": "1.2.3", "score": 0.02, "Passage": "Text B"},
    ]
    ctx = format_context(passages)
    assert "[DocumentID: 1 | PassageID: 4.5.1 | Score: 0.03]" in ctx
    assert "[DocumentID: 2 | PassageID: 1.2.3 | Score: 0.02]" in ctx


def test_generate_answer_refuses_low_rrf_score_without_calling_llm():
    mock_retriever = MagicMock()
    mock_retriever.use_reranker = False
    mock_retriever.retrieve.return_value = [
        {"document_id": 1, "passage_id": "1.1", "score": 0.008, "text": "Unrelated text."}
    ]
    cfg = {"min_rrf_score": 0.015, "min_reranker_score": 0.25, "model": "gemini-2.5-flash", "system_instruction": ""}

    res = generate_answer("What are auto loan rates?", mock_retriever, prompt_cfg=cfg)
    assert res.insufficient_evidence is True
    assert res.citations == []


def test_generate_answer_refuses_low_reranker_score_without_calling_llm():
    mock_retriever = MagicMock()
    mock_retriever.use_reranker = True
    mock_retriever.retrieve.return_value = [
        {"document_id": 1, "passage_id": "1.1", "score": 0.15, "text": "Weak match."}
    ]
    cfg = {"min_rrf_score": 0.015, "min_reranker_score": 0.25, "model": "gemini-2.5-flash", "system_instruction": ""}

    res = generate_answer("What are auto loan rates?", mock_retriever, prompt_cfg=cfg)
    assert res.insufficient_evidence is True
    assert res.citations == []