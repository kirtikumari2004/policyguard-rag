import json
import pickle
from pathlib import Path
import chromadb
from chromadb.utils import embedding_functions
from rank_bm25 import BM25Okapi

DOCS_DIR = Path("data/obliqa_docs")
CHROMA_DIR = "chroma_db"
BM25_PATH = Path("bm25_index.pkl")
COLLECTION_NAME = "policyguard_docs"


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

        # Handle both a list of passage dicts and a single dict wrapper
        items = data if isinstance(data, list) else data.get("Passages", [])
        for idx, item in enumerate(items):
            text = (item.get("Passage") or "").strip()
            if not text:
                continue

            doc_id = int(item.get("DocumentID", 0))
            passage_id = str(item.get("PassageID", ""))
            # Globally unique ID prevents collisions across documents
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

    # Local free embedding model (downloads once, then cached locally)
    embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="BAAI/bge-small-en-v1.5"
    )

    # Reset collection so re-running ingest.py never duplicates passages
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass

    collection = client.create_collection(
        name=COLLECTION_NAME,
        embedding_function=embed_fn,
        metadata={"hnsw:space": "cosine"},
    )

    # Insert in batches of 100
    batch_size = 100
    for i in range(0, len(passages), batch_size):
        batch = passages[i : i + batch_size]
        collection.upsert(
            ids=[p["id"] for p in batch],
            documents=[p["text"] for p in batch],
            metadatas=[
                {
                    "document_id": p["document_id"],
                    "passage_id": p["passage_id"],
                }
                for p in batch
            ],
        )

    count = collection.count()
    print(f"ChromaDB indexed {count} passages.")
    assert count == len(passages), f"Mismatch: ChromaDB has {count}, expected {len(passages)}"


def build_bm25(passages: list[dict]) -> None:
    print(f"Building BM25 index -> {BM25_PATH} ...")
    tokenized_corpus = [p["text"].lower().split() for p in passages]
    bm25 = BM25Okapi(tokenized_corpus)
    with open(BM25_PATH, "wb") as f:
        pickle.dump({"bm25": bm25, "passages": passages}, f)
    print(f"BM25 saved with {len(passages)} passages.")


if __name__ == "__main__":
    all_passages, num_docs, num_words = load_passages(DOCS_DIR)
    print(
        f"Loaded {len(all_passages)} non-empty passages across "
        f"{num_docs} documents ({num_words:,} words) from {DOCS_DIR}."
    )
    build_chroma(all_passages)
    build_bm25(all_passages)
    print("Ingestion complete!")