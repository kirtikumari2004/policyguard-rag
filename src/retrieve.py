import pickle
import re
from pathlib import Path
import chromadb
from chromadb.utils import embedding_functions
from sentence_transformers import CrossEncoder

CHROMA_DIR = "chroma_db"
BM25_PATH = Path("bm25_index.pkl")
COLLECTION_NAME = "policyguard_docs"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has",
    "have", "in", "is", "it", "its", "of", "on", "or", "that", "the", "to",
    "was", "were", "will", "with", "this", "these", "those", "any", "such",
    "may", "must", "shall", "should", "can", "could", "would", "what", "when",
    "where", "which", "who", "how", "does", "do", "did", "if", "into", "than",
    "then", "their", "there", "they", "under", "within", "without", "all",
}


def tokenize(text: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    return [t for t in tokens if t not in STOPWORDS and len(t) > 1]


class HybridRetriever:
    def __init__(
        self,
        use_reranker: bool = True,
        reranker_model: str = RERANKER_MODEL,
        vec_weight: float = 1.0,
        bm25_weight: float = 1.5,
    ):
        self.vec_weight = vec_weight
        self.bm25_weight = bm25_weight

        client = chromadb.PersistentClient(path=CHROMA_DIR)
        embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=EMBED_MODEL
        )
        self.collection = client.get_collection(
            name=COLLECTION_NAME,
            embedding_function=embed_fn,
        )

        with open(BM25_PATH, "rb") as f:
            data = pickle.load(f)
        self.bm25 = data["bm25"]
        self.passages = data["passages"]
        self.passage_by_id = {p["id"]: p for p in self.passages}

        self.use_reranker = use_reranker
        self.reranker = CrossEncoder(reranker_model) if use_reranker else None

    def vector_search(self, query: str, top_k: int = 50) -> list[str]:
        results = self.collection.query(query_texts=[query], n_results=top_k)
        return results["ids"][0] if results["ids"] else []

    def bm25_search(self, query: str, top_k: int = 50) -> list[str]:
        tokens = tokenize(query)
        scores = self.bm25.get_scores(tokens)
        top_indices = sorted(
            range(len(scores)), key=lambda i: scores[i], reverse=True
        )[:top_k]
        return [self.passages[i]["id"] for i in top_indices]

    @staticmethod
    def reciprocal_rank_fusion(
        rank_lists: list[list[str]],
        weights: list[float] | None = None,
        k: int = 60,
    ) -> list[tuple[str, float]]:
        if weights is None:
            weights = [1.0] * len(rank_lists)
        scores: dict[str, float] = {}
        for rlist, w in zip(rank_lists, weights):
            for rank, doc_id in enumerate(rlist, start=1):
                scores[doc_id] = scores.get(doc_id, 0.0) + w / (k + rank)
        return sorted(scores.items(), key=lambda x: x[1], reverse=True)

    def retrieve(
        self,
        query: str,
        top_k_candidates: int = 30,
        top_n: int = 5,
        stage1_k: int = 50,
    ) -> list[dict]:
        vec_ids = self.vector_search(query, top_k=max(stage1_k, top_k_candidates))
        bm25_ids = self.bm25_search(query, top_k=max(stage1_k, top_k_candidates))

        fused = self.reciprocal_rank_fusion(
            [vec_ids, bm25_ids],
            weights=[self.vec_weight, self.bm25_weight],
        )
        candidate_ids = [doc_id for doc_id, _ in fused[:top_k_candidates]]
        candidates = [
            self.passage_by_id[i] for i in candidate_ids if i in self.passage_by_id
        ]

        if not self.use_reranker or not candidates:
            results = []
            for p, (_, score) in zip(candidates[:top_n], fused[:top_n]):
                item = dict(p)
                item["score"] = round(score, 4)
                results.append(item)
            return results

        pairs = [(query, c["text"]) for c in candidates]
        ce_scores = self.reranker.predict(pairs)
        ranked = sorted(zip(candidates, ce_scores), key=lambda x: x[1], reverse=True)

        results = []
        for passage, score in ranked[:top_n]:
            item = dict(passage)
            item["score"] = round(float(score), 4)
            results.append(item)
        return results


if __name__ == "__main__":
    retriever = HybridRetriever(use_reranker=True)
    test_query = "What are the obligations of an Authorised Person regarding record keeping?"
    hits = retriever.retrieve(test_query, top_n=5)

    print(f"\nQuery: {test_query}\n" + "-" * 60)
    for i, h in enumerate(hits, start=1):
        print(
            f"[{i}] Doc {h['document_id']} | Passage {h['passage_id']} | Score: {h['score']}"
        )
        print(f"    {h['text'][:200]}...\n")