import json
import time
from pathlib import Path
from src.retrieve import HybridRetriever

TEST_PATH = Path("data/obliQA_test.json")
INDEXED_DOCS = {1, 2, 3}
MAX_QUESTIONS = 30  # Fast local benchmark; raise to 60+ anytime


def load_filtered_eval_set(limit: int = MAX_QUESTIONS) -> list[dict]:
    with open(TEST_PATH, "r", encoding="utf-8") as f:
        raw = json.load(f)

    eval_items = []
    for item in raw:
        passages = item.get("Passages", [])
        if not passages:
            continue
        # Keep questions where all gold passages belong to our indexed Docs 1, 2, 3
        if all(int(p["DocumentID"]) in INDEXED_DOCS for p in passages):
            gold_keys = {
                f"{int(p['DocumentID'])}:{str(p['PassageID'])}" for p in passages
            }
            eval_items.append({"question": item["Question"], "gold": gold_keys})
            if len(eval_items) >= limit:
                break
    return eval_items


def evaluate_method(
    name: str,
    eval_items: list[dict],
    retrieve_fn,
    top_n: int = 5,
) -> dict:
    recalls = []
    mrrs = []
    latencies_ms = []

    for item in eval_items:
        t0 = time.perf_counter()
        hits = retrieve_fn(item["question"], top_n)
        latencies_ms.append((time.perf_counter() - t0) * 1000)

        retrieved_keys = [f"{h['document_id']}:{h['passage_id']}" for h in hits]
        gold = item["gold"]

        # Recall@5: fraction of gold passages found in top 5
        found = len(gold.intersection(retrieved_keys))
        recalls.append(found / len(gold))

        # MRR: reciprocal rank of the first relevant passage
        rr = 0.0
        for rank, key in enumerate(retrieved_keys, start=1):
            if key in gold:
                rr = 1.0 / rank
                break
        mrrs.append(rr)

    return {
        "method": name,
        "recall_at_5": sum(recalls) / len(recalls),
        "mrr": sum(mrrs) / len(mrrs),
        "avg_latency_ms": sum(latencies_ms) / len(latencies_ms),
    }


if __name__ == "__main__":
    eval_items = load_filtered_eval_set()
    print(f"Loaded {len(eval_items)} ground-truth questions for Docs {sorted(INDEXED_DOCS)}.\n")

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

    results = [
        evaluate_method("Vector Only (ChromaDB)", eval_items, vector_only),
        evaluate_method("Hybrid (BM25 + Vector + RRF)", eval_items, hybrid_no_rerank),
        evaluate_method("Hybrid + Cross-Encoder Reranker", eval_items, hybrid_with_rerank),
    ]

    print("| Retrieval Method | Recall@5 | MRR | Avg Latency (ms) |")
    print("| :--- | :---: | :---: | :---: |")
    for r in results:
        print(
            f"| {r['method']} | {r['recall_at_5']:.3f} | {r['mrr']:.3f} | {r['avg_latency_ms']:.1f} |"
        )