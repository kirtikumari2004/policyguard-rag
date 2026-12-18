import os
import time
import yaml
from pathlib import Path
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


def format_context(passages: list[dict]) -> str:
    blocks = []
    for p in passages:
        blocks.append(
            f"[DocumentID: {p['document_id']} | PassageID: {p['passage_id']} | Score: {p['score']}]\n"
            f"{p['text']}"
        )
    return "\n\n---\n\n".join(blocks)


def generate_answer(
    query: str,
    retriever: HybridRetriever,
    prompt_cfg: dict | None = None,
    top_n: int = 5,
) -> ComplianceAnswer:
    cfg = prompt_cfg or load_prompt_config()
    passages = retriever.retrieve(query, top_n=top_n)

    # Confidence gate: refuse before calling the LLM if retrieval score is too low
    if not passages or passages[0]["score"] < cfg.get("min_reranker_score", 0.25):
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
    return response.parsed


if __name__ == "__main__":
    retriever = HybridRetriever(use_reranker=True)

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