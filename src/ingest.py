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


def load_passages(docs_dir: Path) -> list[dict]:
    passages = []
    json_files = sorted(docs_dir.glob("*.json"))
    if not json_files:
        raise FileNotFoundError(f"No JSON files found in {docs_dir.resolve()}")

    for fp in json_files:
        with open(fp, "r", encoding="utf-8") as f:
            data = json.load(f)

        # Handle both a list of passage dicts and a single dict wrapper
        items = data if isinstance(data, list) else data.get("Passages", [])
        for item in items:
            text = (item.get("Passage") or "").strip()
            if not text:
                continue
            passages.append(
                {
                    "id": str(item.get("ID", f"{item.get('DocumentID')}_{item.get('PassageID')}")),
                    "document_id": int(item.get("DocumentID", 0)),
                    "passage_id": str(item.get("PassageID", "")),
                    "text": text,
                }
            )
    return passages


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
        collection.add(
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
    print(f"ChromaDB indexed {collection.count()} passages.")


def build_bm25(passages: list[dict]) -> None:
    print(f"Building BM25 index -> {BM25_PATH} ...")
    tokenized_corpus = [p["text"].lower().split() for p in passages]
    bm25 = BM25Okapi(tokenized_corpus)
    with open(BM25_PATH, "wb") as f:
        pickle.dump({"bm25": bm25, "passages": passages}, f)
    print(f"BM25 saved with {len(passages)} passages.")


if __name__ == "__main__":
    all_passages = load_passages(DOCS_DIR)
    print(f"Loaded {len(all_passages)} non-empty passages from {DOCS_DIR}.")
    build_chroma(all_passages)
    build_bm25(all_passages)
    print("Ingestion complete!")