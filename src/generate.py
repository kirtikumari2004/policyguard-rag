import os
import re
import time
import yaml
from pathlib import Path
from typing import Any
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from google import genai
from google.genai import types

from src.retrieve import HybridRetriever

load_dotenv()

PROMPT_PATH = Path("prompts/v1.yaml")


class Citation(BaseModel):
    document_id: int = Field(description="Exact DocumentID of the source passage")
    passage_id: str = Field(description="Exact PassageID of the source passage")
    quote: str = Field(description="Short verbatim quote supporting the claim")


class ComplianceAnswer(BaseModel):
    answer: str = Field(description="Clear, concise answer grounded strictly in the passages")
    citations: list[Citation] = Field(default_factory=list)
    insufficient_evidence: bool = Field(
        description="True if the provided passages do not support answering the question"
    )


def load_prompt_config(path: Path = PROMPT_PATH) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def format_context(passages: list[dict[str, Any]]) -> str:
    blocks = []
    for p in passages:
        doc_id = p.get("document_id", p.get("DocumentID", ""))
        passage_id = p.get("passage_id", p.get("PassageID", ""))
        score = p.get("score", 0.0)
        text = p.get("text", p.get("Passage", ""))
        blocks.append(
            f"[DocumentID: {doc_id} | PassageID: {passage_id} | Score: {score}]\n"
            f"{text}"
        )
    return "\n\n---\n\n".join(blocks)


def _normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", str(text)).strip().lower()


def verify_citations(
    answer: ComplianceAnswer,
    passages: list[dict[str, Any]],
) -> tuple[ComplianceAnswer, list[str]]:
    """Deterministically verify that every cited quote appears verbatim in its passage.

    Returns (verified_answer, warnings).
    """
    passage_map: dict[tuple[int, str], str] = {}
    for p in passages:
        doc_id = p.get("document_id", p.get("DocumentID"))
        passage_id = p.get("passage_id", p.get("PassageID"))
        text = p.get("text", p.get("Passage", ""))
        if doc_id is not None and passage_id is not None:
            passage_map[(int(doc_id), str(passage_id))] = _normalize_ws(text)

    verified: list[Citation] = []
    warnings: list[str] = []

    for c in answer.citations:
        key = (int(c.document_id), str(c.passage_id))
        source_text = passage_map.get(key)
        if source_text is None:
            warnings.append(
                f"Unretrieved citation dropped: Doc {c.document_id}, Passage {c.passage_id}"
            )
            continue
        if _normalize_ws(c.quote) and _normalize_ws(c.quote) in source_text:
            verified.append(c)
        else:
            warnings.append(
                f"Non-verbatim quote dropped: Doc {c.document_id}, Passage {c.passage_id}"
            )

    if not verified and not answer.insufficient_evidence:
        return (
            ComplianceAnswer(
                answer="Insufficient verified regulatory evidence to support the generated answer.",
                citations=[],
                insufficient_evidence=True,
            ),
            warnings,
        )

    return (
        ComplianceAnswer(
            answer=answer.answer,
            citations=verified,
            insufficient_evidence=answer.insufficient_evidence,
        ),
        warnings,
    )


def generate_answer(
    query: str,
    retriever: HybridRetriever,
    prompt_cfg: dict | None = None,
    top_n: int = 5,
) -> ComplianceAnswer:
    cfg = prompt_cfg or load_prompt_config()
    passages = retriever.retrieve(query, top_n=top_n)

    # Confidence gate calibrated to the active scorer (RRF vs Cross-Encoder)
    use_reranker = getattr(retriever, "use_reranker", False)
    min_score = (
        cfg.get("min_reranker_score", 0.25)
        if use_reranker
        else cfg.get("min_rrf_score", 0.015)
    )
    if not passages or passages[0]["score"] < min_score:
        return ComplianceAnswer(
            answer="Insufficient regulatory evidence to answer this question.",
            citations=[],
            insufficient_evidence=True,
        )

    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    context = format_context(passages)
    user_content = f"Regulatory Passages:\n{context}\n\nQuestion: {query}"

    response = None
    for attempt in range(3):
        try:
            response = client.models.generate_content(
                model=cfg["model"],
                contents=user_content,
                config=types.GenerateContentConfig(
                    system_instruction=cfg["system_instruction"],
                    response_mime_type="application/json",
                    response_schema=ComplianceAnswer,
                    temperature=0.0,
                ),
            )
            break
        except Exception as e:
            if "503" in str(e) and attempt < 2:
                wait = 2 ** (attempt + 1)
                print(f"Model busy (503). Retrying in {wait}s...")
                time.sleep(wait)
            else:
                raise

    verified_answer, warnings = verify_citations(response.parsed, passages)
    for w in warnings:
        print(f"[CITATION WARNING] {w}")
    return verified_answer


if __name__ == "__main__":
    retriever = HybridRetriever(use_reranker=False)

    # 1. Answerable regulatory question
    q1 = "What are the obligations of an Authorised Person regarding record keeping?"
    print(f"\n=== TEST 1 (Answerable) ===\nQ: {q1}")
    res1 = generate_answer(q1, retriever)
    print(res1.model_dump_json(indent=2))

    # 2. Out-of-scope question to test the refusal gate
    q2 = "What are the interest rates on personal auto loans?"
    print(f"\n=== TEST 2 (Refusal Gate) ===\nQ: {q2}")
    res2 = generate_answer(q2, retriever)
    print(res2.model_dump_json(indent=2))