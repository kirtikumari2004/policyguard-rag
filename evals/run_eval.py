import json
import math
import os
import time
from pathlib import Path
from dotenv import load_dotenv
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

TEST_PATH = Path("data/obliQA_test.json")
INDEXED_DOCS = set(range(1, 16))  # Docs 1-15
IN_SCOPE_LIMIT = 20  # Keep small to avoid Gemini rate limits; raise anytime
TOP_N = 8             # Matches your Streamlit UI default
USE_RERANKER = True   # Cross-encoder gives relevance scores (not just rank position) 
REQUEST_DELAY_SEC = 4.5  # Stays under 15 RPM free-tier limit

OUT_OF_SCOPE_QUERIES = [
    "What are the current interest rates on personal auto loans?",
    "How do I file my federal income tax return in the United States?",
    "What is the speed limit on interstate highways in Texas?",
    "What are the symptoms and treatment for seasonal influenza?",
    "How do I renew a tourist passport at the Indian embassy?",
    "What is the penalty for jaywalking in London?",
    "Can you give me a recipe for chocolate chip cookies?",
    "What are the SEC Form 10-K filing deadlines for US public companies?",
    "How do I fix a leaky kitchen faucet?",
    "What is the offside rule in FIFA World Cup football?",
    "Which laptop is best for video editing under $1000?",
    "What are the divorce alimony laws in California?",
    "How much protein should a runner eat after a marathon?",
    "What is the capital of Australia?",
    "How do I calculate compound interest on a home mortgage?",
    "What are the GDPR cookie consent banner rules in the European Union?",
    "How do I train a golden retriever puppy to sit?",
    "What is the baggage weight allowance for economy flights on Emirates?",
    "How do I center a div vertically using CSS Flexbox?",
    "What are the minimum wage laws in Ontario, Canada?",
]


def load_in_scope_questions(limit: int = IN_SCOPE_LIMIT) -> list[dict]:
    with open(TEST_PATH, "r", encoding="utf-8") as f:
        raw = json.load(f)

    items = []
    for item in raw:
        passages = item.get("Passages", [])
        if not passages:
            continue
        if all(int(p["DocumentID"]) in INDEXED_DOCS for p in passages):
            gold = {(int(p["DocumentID"]), str(p["PassageID"])) for p in passages}
            items.append({"question": item["Question"], "gold": gold})
            if len(items) >= limit:
                break
    return items


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * (p / 100.0)
    f, c = math.floor(k), math.ceil(k)
    if f == c:
        return s[int(k)]
    return s[f] * (c - k) + s[c] * (k - f)


def compute_retrieval_metrics(
    passages: list[dict], gold: set[tuple[int, str]]
) -> tuple[bool, float, float]:
    """Return (hit, recall, reciprocal_rank) for a single query."""
    if not gold:
        return False, 0.0, 0.0

    retrieved = [
        (int(p.get("document_id", p.get("DocumentID"))), str(p.get("passage_id", p.get("PassageID"))))
        for p in passages
    ]
    hits = [i for i, key in enumerate(retrieved, start=1) if key in gold]
    hit = len(hits) > 0
    recall = len(set(retrieved) & gold) / len(gold)
    rr = (1.0 / hits[0]) if hits else 0.0
    return hit, recall, rr


def run_single(
    query: str,
    retriever: HybridRetriever,
    client: genai.Client,
    cfg: dict,
    min_score: float,
    top_n: int = TOP_N,
    gold: set[tuple[int, str]] | None = None,
) -> dict:
    t0 = time.perf_counter()
    passages = retriever.retrieve(query, top_n=top_n)
    top_score = passages[0]["score"] if passages else 0.0

    gold_hit, recall, rr = (
        compute_retrieval_metrics(passages, gold) if gold is not None else (False, 0.0, 0.0)
    )

    # 1. Confidence refusal gate
    if not passages or top_score < min_score:
        return {
            "query": query,
            "gated_refusal": True,
            "insufficient_evidence": True,
            "failure_reason": "GATED_REFUSAL",
            "gold_hit": gold_hit,
            "recall": recall,
            "rr": rr,
            "top_score": top_score,
            "schema_valid": True,
            "all_citations_verified": True,
            "warnings": [],
            "latency_ms": (time.perf_counter() - t0) * 1000,
        }

    # 2. LLM generation with Pydantic schema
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
            err = str(e)
            if ("429" in err or "503" in err) and attempt < 2:
                wait = 30 if "429" in err else 2 ** (attempt + 1)
                print(f"    [Retry {attempt + 1}] {wait}s wait...")
                time.sleep(wait)
                continue
            raise

    latency_ms = (time.perf_counter() - t0) * 1000
    parsed = getattr(response, "parsed", None)
    if not isinstance(parsed, ComplianceAnswer):
        return {
            "query": query,
            "gated_refusal": False,
            "insufficient_evidence": True,
            "failure_reason": "SCHEMA_INVALID",
            "gold_hit": gold_hit,
            "recall": recall,
            "rr": rr,
            "top_score": top_score,
            "schema_valid": False,
            "all_citations_verified": False,
            "warnings": ["Failed Pydantic ComplianceAnswer validation"],
            "latency_ms": latency_ms,
        }

    verified_answer, warnings = verify_citations(parsed, passages)
    failure_reason = None
    if verified_answer.insufficient_evidence:
        failure_reason = (
            "LLM_REFUSED"
            if parsed.insufficient_evidence
            else f"ALL_CITATIONS_DROPPED ({len(warnings)} warnings)"
        )
        print(f"    -> [{failure_reason} | gold_hit={gold_hit}] {query[:65]}...")

    return {
        "query": query,
        "gated_refusal": False,
        "insufficient_evidence": verified_answer.insufficient_evidence,
        "failure_reason": failure_reason,
        "gold_hit": gold_hit,
        "recall": recall,
        "rr": rr,
        "top_score": top_score,
        "schema_valid": True,
        "all_citations_verified": len(warnings) == 0,
        "warnings": warnings,
        "latency_ms": latency_ms,
    }


if __name__ == "__main__":
    cfg = load_prompt_config()
    retriever = HybridRetriever(use_reranker=USE_RERANKER)
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    min_score = (
        cfg.get("min_reranker_score", 0.25)
        if USE_RERANKER
        else cfg.get("min_rrf_score", 0.015)
    )

    in_scope = load_in_scope_questions()
    print(f"Running In-Scope Eval ({len(in_scope)} ObliQA queries, Docs 1-15, top_n={TOP_N})...")
    in_results = []
    for i, item in enumerate(in_scope, start=1):
        res = run_single(
            item["question"],
            retriever,
            client,
            cfg,
            min_score,
            top_n=TOP_N,
            gold=item["gold"],
        )
        in_results.append(res)
        if not res["gated_refusal"]:
            time.sleep(REQUEST_DELAY_SEC)
        print(
            f"  [{i}/{len(in_scope)}] "
            f"refused={res['insufficient_evidence']} | "
            f"gold_hit={res['gold_hit']} | "
            f"schema={res['schema_valid']} | "
            f"verified={res['all_citations_verified']}"
        )

    print(f"\nRunning Out-of-Scope Refusal Eval ({len(OUT_OF_SCOPE_QUERIES)} queries)...")
    oos_results = []
    for i, q in enumerate(OUT_OF_SCOPE_QUERIES, start=1):
        res = run_single(q, retriever, client, cfg, min_score, top_n=TOP_N)
        oos_results.append(res)
        if not res["gated_refusal"]:
            time.sleep(REQUEST_DELAY_SEC)
        print(
            f"  [{i}/{len(OUT_OF_SCOPE_QUERIES)}] "
            f"refused={res['insufficient_evidence']} (gated={res['gated_refusal']}, "
            f"top_score={res['top_score']:.4f})"
        )

    # Metrics
    llm_calls = [r for r in in_results + oos_results if not r["gated_refusal"]]
    schema_rate = (
        sum(r["schema_valid"] for r in llm_calls) / len(llm_calls)
        if llm_calls
        else 1.0
    )
    grounded = [r for r in in_results if not r["insufficient_evidence"]]
    citation_pass_rate = (
        sum(r["all_citations_verified"] for r in grounded) / len(grounded)
        if grounded
        else 0.0
    )
    oos_refusal_rate = sum(r["insufficient_evidence"] for r in oos_results) / len(
        oos_results
    )
    hit_rate = sum(r["gold_hit"] for r in in_results) / len(in_results) if in_results else 0.0
    avg_recall = sum(r["recall"] for r in in_results) / len(in_results) if in_results else 0.0
    mrr = sum(r["rr"] for r in in_results) / len(in_results) if in_results else 0.0
    latencies = [r["latency_ms"] for r in llm_calls]

    print("\n| Metric | Value |")
    print("| :--- | :---: |")
    print(f"| In-Scope Queries Evaluated | {len(in_results)} |")
    print(f"| Retrieval Hit Rate @{TOP_N} | {hit_rate * 100:.1f}% |")
    print(f"| Retrieval Recall@{TOP_N} | {avg_recall:.3f} |")
    print(f"| Retrieval MRR@{TOP_N} | {mrr:.3f} |")
    print(f"| Grounded Answers Returned | {len(grounded)} / {len(in_results)} |")
    print(f"| Structured Schema Validity (First Try) | {schema_rate * 100:.1f}% |")
    print(f"| Citation Verification Pass Rate (Zero Drops) | {citation_pass_rate * 100:.1f}% |")
    print(f"| Out-of-Scope Refusal Rate ({len(oos_results)} queries) | {oos_refusal_rate * 100:.1f}% |")
    print(f"| End-to-End p50 / p95 Latency (LLM calls) | {percentile(latencies, 50):.0f} / {percentile(latencies, 95):.0f} ms |")

    # Diagnostic breakdown of in-scope refusals
    refused_in = [r for r in in_results if r["insufficient_evidence"]]
    if refused_in:
        llm_refused_miss = sum(
            1 for r in refused_in if r["failure_reason"] == "LLM_REFUSED" and not r["gold_hit"]
        )
        llm_refused_hit = sum(
            1 for r in refused_in if r["failure_reason"] == "LLM_REFUSED" and r["gold_hit"]
        )
        quotes_dropped = sum(
            1 for r in refused_in if (r["failure_reason"] or "").startswith("ALL_CITATIONS_DROPPED")
        )
        gated = sum(1 for r in refused_in if r["failure_reason"] == "GATED_REFUSAL")
        print(f"\n### In-Scope Refusal Breakdown ({len(refused_in)})")
        print(f"- Gated before LLM: {gated}")
        print(f"- LLM refused (gold passage NOT in top-{TOP_N}): {llm_refused_miss}")
        print(f"- LLM refused (gold passage WAS in top-{TOP_N}): {llm_refused_hit}")
        print(f"- All citations dropped by verifier: {quotes_dropped}")

    missed_refusals = [r for r in oos_results if not r["insufficient_evidence"]]
    if missed_refusals:
        print(f"\n### Missed Out-of-Scope Refusals ({len(missed_refusals)})")
        for r in missed_refusals:
            print(f"- {r['query']}")

    warned = [r for r in in_results if r["warnings"]]
    if warned:
        print(f"\n### In-Scope Citation Warnings ({len(warned)})")
        for r in warned[:5]:
            print(f"- {r['query']}")
            for w in r["warnings"]:
                print(f"  - {w}")