import argparse
import json
import pickle
import re
from pathlib import Path
import chromadb
from chromadb.utils import embedding_functions
from rank_bm25 import BM25Okapi

DOCS_DIR = Path("data/obliqa_docs")
CHROMA_DIR = "chroma_db"
BM25_PATH = Path("bm25_index.pkl")
COLLECTION_NAME = "policyguard_docs"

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


def load_passages(docs_dir: Path) -> tuple[list[dict], int, int]:
    passages = []
    json_files = sorted(docs_dir.glob("*.json"))
    if not json_files:
        raise FileNotFoundError(f"No JSON files found in {docs_dir.resolve()}")

    seen_ids: set[str] = set()
    total_words = 0

    for fp in json_files:
        with open(fp, "r", encoding="utf-8") as f:
            data = json.load(f)

        items = data if isinstance(data, list) else data.get("Passages", [])
        for idx, item in enumerate(items):
            text = (item.get("Passage") or "").strip()
            if not text:
                continue

            doc_id = int(item.get("DocumentID", 0))
            passage_id = str(item.get("PassageID", ""))
            unique_id = f"doc{doc_id}_{passage_id}_{idx}"
            if unique_id in seen_ids:
                unique_id = f"{unique_id}_{len(seen_ids)}"
            seen_ids.add(unique_id)

            total_words += len(text.split())
            passages.append(
                {
                    "id": unique_id,
                    "document_id": doc_id,
                    "passage_id": passage_id,
                    "text": text,
                }
            )

    return passages, len(json_files), total_words


def build_chroma(passages: list[dict]) -> None:
    print(f"Building ChromaDB index in ./{CHROMA_DIR} ...")
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="BAAI/bge-small-en-v1.5"
    )

    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass

    collection = client.create_collection(
        name=COLLECTION_NAME,
        embedding_function=embed_fn,
        metadata={"hnsw:space": "cosine"},
    )

    batch_size = 100
    for i in range(0, len(passages), batch_size):
        batch = passages[i : i + batch_size]
        collection.upsert(
            ids=[p["id"] for p in batch],
            documents=[p["text"] for p in batch],
            metadatas=[
                {"document_id": p["document_id"], "passage_id": p["passage_id"]}
                for p in batch
            ],
        )

    count = collection.count()
    print(f"ChromaDB indexed {count} passages.")
    assert count == len(passages), f"Mismatch: ChromaDB has {count}, expected {len(passages)}"


def build_bm25(passages: list[dict]) -> None:
    print(f"Building BM25 index -> {BM25_PATH} ...")
    tokenized_corpus = [tokenize(p["text"]) for p in passages]
    bm25 = BM25Okapi(tokenized_corpus)
    with open(BM25_PATH, "wb") as f:
        pickle.dump({"bm25": bm25, "passages": passages}, f)
    print(f"BM25 saved with {len(passages)} passages.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--bm25-only", action="store_true", help="Skip ChromaDB rebuild")
    args = parser.parse_args()

    all_passages, num_docs, num_words = load_passages(DOCS_DIR)
    print(
        f"Loaded {len(all_passages)} non-empty passages across "
        f"{num_docs} documents ({num_words:,} words) from {DOCS_DIR}."
    )
    if not args.bm25_only:
        build_chroma(all_passages)
    build_bm25(all_passages)
    print("Ingestion complete!")