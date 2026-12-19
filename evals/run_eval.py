import json
import math
import time
from pathlib import Path
from src.retrieve import HybridRetriever

TEST_PATH = Path("data/obliQA_test.json")
INDEXED_DOCS = set(range(1, 16))  # Docs 1-15
MAX_QUESTIONS = 100


def load_filtered_eval_set(limit: int = MAX_QUESTIONS) -> list[dict]:
    with open(TEST_PATH, "r", encoding="utf-8") as f:
        raw = json.load(f)

    eval_items = []
    for item in raw:
        passages = item.get("Passages", [])
        if not passages:
            continue
        # Keep questions where all gold passages belong to our indexed Docs 1-15
        if all(int(p["DocumentID"]) in INDEXED_DOCS for p in passages):
            gold_keys = {
                f"{int(p['DocumentID'])}:{str(p['PassageID'])}" for p in passages
            }
            eval_items.append({"question": item["Question"], "gold": gold_keys})
            if len(eval_items) >= limit:
                break
    return eval_items


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    sorted_vals = sorted(values)
    k = (len(sorted_vals) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return sorted_vals[int(k)]
    return sorted_vals[f] * (c - k) + sorted_vals[c] * (k - f)


def evaluate_method(
    name: str,
    eval_items: list[dict],
    retrieve_fn,
    top_n: int = 5,
) -> tuple[dict, list[dict]]:
    recalls = []
    mrrs = []
    latencies_ms = []
    failures = []

    for item in eval_items:
        t0 = time.perf_counter()
        hits = retrieve_fn(item["question"], top_n)
        latencies_ms.append((time.perf_counter() - t0) * 1000)

        retrieved_keys = [f"{h['document_id']}:{h['passage_id']}" for h in hits]
        gold = item["gold"]

        # Recall@5: fraction of gold passages found in top 5
        found = len(gold.intersection(retrieved_keys))
        recall = found / len(gold)
        recalls.append(recall)

        # MRR: reciprocal rank of the first relevant passage
        rr = 0.0
        for rank, key in enumerate(retrieved_keys, start=1):
            if key in gold:
                rr = 1.0 / rank
                break
        mrrs.append(rr)

        if recall < 1.0:
            failures.append(
                {
                    "question": item["question"],
                    "recall": recall,
                    "gold": sorted(gold),
                    "retrieved": retrieved_keys,
                }
            )

    summary = {
        "method": name,
        "recall_at_5": sum(recalls) / len(recalls),
        "mrr": sum(mrrs) / len(mrrs),
        "p50_ms": percentile(latencies_ms, 50),
        "p95_ms": percentile(latencies_ms, 95),
    }
    return summary, failures


if __name__ == "__main__":
    eval_items = load_filtered_eval_set()
    print(
        f"Loaded {len(eval_items)} ground-truth questions "
        f"for Docs {min(INDEXED_DOCS)}-{max(INDEXED_DOCS)}.\n"
    )

    retriever = HybridRetriever(use_reranker=True)

    # 1. Vector-only baseline
    def vector_only(query: str, top_n: int) -> list[dict]:
        ids = retriever.vector_search(query, top_k=top_n)
        return [retriever.passage_by_id[i] for i in ids if i in retriever.passage_by_id]

    # 2. Hybrid (BM25 + Vector + RRF) without reranker
    def hybrid_no_rerank(query: str, top_n: int) -> list[dict]:
        vec_ids = retriever.vector_search(query, top_k=20)
        bm25_ids = retriever.bm25_search(query, top_k=20)
        fused = retriever.reciprocal_rank_fusion([vec_ids, bm25_ids])
        return [
            retriever.passage_by_id[doc_id]
            for doc_id, _ in fused[:top_n]
            if doc_id in retriever.passage_by_id
        ]

    # 3. Full Pipeline (Hybrid + Cross-Encoder Reranker)
    def hybrid_with_rerank(query: str, top_n: int) -> list[dict]:
        return retriever.retrieve(query, top_k_candidates=20, top_n=top_n)

    r1, _ = evaluate_method("Vector Only (ChromaDB)", eval_items, vector_only)
    r2, _ = evaluate_method("Hybrid (BM25 + Vector + RRF)", eval_items, hybrid_no_rerank)
    r3, r3_failures = evaluate_method(
        "Hybrid + Cross-Encoder Reranker", eval_items, hybrid_with_rerank
    )

    print("| Retrieval Method | Recall@5 | MRR | p50 (ms) | p95 (ms) |")
    print("| :--- | :---: | :---: | :---: | :---: |")
    for r in (r1, r2, r3):
        print(
            f"| {r['method']} | {r['recall_at_5']:.3f} | {r['mrr']:.3f} | "
            f"{r['p50_ms']:.1f} | {r['p95_ms']:.1f} |"
        )

    print(f"\n### Top 5 Failed Queries (Hybrid + Reranker) — {len(r3_failures)}/{len(eval_items)} imperfect")
    for idx, f in enumerate(r3_failures[:5], start=1):
        print(f"\n{idx}. [Recall={f['recall']:.2f}] {f['question']}")
        print(f"   Gold:      {f['gold']}")
        print(f"   Retrieved: {f['retrieved']}")