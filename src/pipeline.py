import os
import time
from dotenv import load_dotenv
from langfuse import get_client
from google import genai
from google.genai import types

from src.retrieve import HybridRetriever
from src.generate import (
    ComplianceAnswer,
    format_context,
    load_prompt_config,
    verify_citations,
)

load_dotenv()

langfuse = get_client()


def run_policyguard(
    query: str,
    retriever: HybridRetriever,
    top_n: int = 5,
) -> ComplianceAnswer:
    cfg = load_prompt_config()

    with langfuse.start_as_current_observation(
        as_type="span",
        name="policyguard-query",
        input={"query": query},
        metadata={"prompt_version": cfg.get("version", "v1")},
    ) as root_span:
        # 1. Trace Hybrid Retrieval (and optional Reranking)
        with langfuse.start_as_current_observation(
            as_type="span",
            name="hybrid-retrieve-rerank",
            input={"query": query, "top_n": top_n, "use_reranker": retriever.use_reranker},
        ) as retrieve_span:
            passages = retriever.retrieve(query, top_n=top_n)
            retrieve_span.update(
                output={
                    "num_passages": len(passages),
                    "top_score": passages[0]["score"] if passages else 0.0,
                    "passage_ids": [f"{p['document_id']}:{p['passage_id']}" for p in passages],
                }
            )

        # 2. Confidence / Refusal Gate (scale threshold to match scorer)
        min_score = (
            cfg.get("min_reranker_score", 0.25)
            if retriever.use_reranker
            else cfg.get("min_rrf_score", 0.015)
        )
        if not passages or passages[0]["score"] < min_score:
            result = ComplianceAnswer(
                answer="Insufficient regulatory evidence to answer this question.",
                citations=[],
                insufficient_evidence=True,
            )
            root_span.update(
                output=result.model_dump(),
                metadata={"refused": True, "reason": "low_retrieval_score"},
            )
            return result

        # 3. Trace Gemini Generation
        context = format_context(passages)
        user_content = f"Regulatory Passages:\n{context}\n\nQuestion: {query}"
        client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

        with langfuse.start_as_current_observation(
            as_type="generation",
            name="gemini-compliance-generation",
            model=cfg["model"],
            input={"system_instruction": cfg["system_instruction"], "user": user_content},
        ) as gen_span:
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
                        time.sleep(2 ** (attempt + 1))
                    else:
                        raise

            raw_result = response.parsed
            gen_span.update(output=raw_result.model_dump())

        # 4. Deterministic Citation Verification
        with langfuse.start_as_current_observation(
            as_type="span",
            name="citation-verification",
            input={"num_raw_citations": len(raw_result.citations)},
        ) as verify_span:
            verified_result, warnings = verify_citations(raw_result, passages)
            verify_span.update(
                output={
                    "num_verified_citations": len(verified_result.citations),
                    "warnings": warnings,
                    "insufficient_evidence": verified_result.insufficient_evidence,
                }
            )
            for w in warnings:
                print(f"[CITATION WARNING] {w}")

        root_span.update(
            output=verified_result.model_dump(),
            metadata={
                "refused": verified_result.insufficient_evidence,
                "num_verified_citations": len(verified_result.citations),
                "citation_warnings": len(warnings),
            },
        )
        return verified_result


if __name__ == "__main__":
    retriever = HybridRetriever(use_reranker=False)

    q1 = "What are the obligations of a Relevant Person regarding record keeping?"
    print(f"\nQ1: {q1}")
    res1 = run_policyguard(q1, retriever)
    print(res1.model_dump_json(indent=2))

    q2 = "What are the interest rates on personal auto loans?"
    print(f"\nQ2: {q2}")
    res2 = run_policyguard(q2, retriever)
    print(res2.model_dump_json(indent=2))

    # Flush so short-lived CLI scripts finish sending traces before exit
    langfuse.flush()
    print("\nTraces flushed to Langfuse!")