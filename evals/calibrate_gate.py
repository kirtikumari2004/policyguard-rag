from evals.run_eval import load_in_scope_questions, OUT_OF_SCOPE_QUERIES
from src.retrieve import HybridRetriever

retriever = HybridRetriever(use_reranker=True)

in_scores = [
    retriever.retrieve(item["question"], top_n=8)[0]["score"]
    for item in load_in_scope_questions(limit=20)
]
oos_scores = [
    retriever.retrieve(q, top_n=8)[0]["score"]
    for q in OUT_OF_SCOPE_QUERIES
]

print(f"In-scope  (min / median / max): {min(in_scores):.2f} / {sorted(in_scores)[len(in_scores)//2]:.2f} / {max(in_scores):.2f}")
print(f"Out-of-scope (min / median / max): {min(oos_scores):.2f} / {sorted(oos_scores)[len(oos_scores)//2]:.2f} / {max(oos_scores):.2f}")

# Test candidate thresholds
print("\nThreshold | In-Scope Gated (Lower=Better) | OOS Gated (Higher=Better)")
for t in [-6.0, -4.0, -2.0, -1.0, 0.0, 0.25, 1.0]:
    in_gated = sum(s < t for s in in_scores)
    oos_gated = sum(s < t for s in oos_scores)
    print(f"{t:>9.2f} | {in_gated:>2}/20 ({in_gated/20*100:>4.0f}%)                  | {oos_gated:>2}/20 ({oos_gated/20*100:>4.0f}%)")