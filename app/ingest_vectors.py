"""
app/ingest_vectors.py
Read both embeddings files and ingest into ChromaDB.
We will:
 - use ST (sentence-transformers) embedding as the primary embedding for retrieval
 - store the USE (tf) embedding inside the metadata for research/analysis

Run:
    python -m app.ingest_vectors
"""

import json
from pathlib import Path
from app.config import CHROMA_DB, DATA_PROCESSED
import chromadb
from chromadb.config import Settings

# Paths to the embeddings files written by previous scripts
st_path = Path(DATA_PROCESSED) / "embeddings_st.json"
use_path = Path(DATA_PROCESSED) / "embeddings_tf_use.json"

def load_json(path: Path):
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8"))

def ingest_chroma():
    # Load records
    st_records = load_json(st_path)
    use_records = {r["id"]: r for r in load_json(use_path)}  # map id -> record for quick lookup

    if not st_records:
        raise FileNotFoundError(f"No ST embeddings found at {st_path}. Run embed_st.py first.")

    # Create Chroma client with persistent directory
    client = chromadb.Client(Settings(chroma_db_impl="duckdb+parquet", persist_directory=str(CHROMA_DB)))
    # Get or create collection
    collection = client.get_or_create_collection(name="akrre_collection")

    # Prepare upsert lists
    ids = []
    documents = []
    metadatas = []
    embeddings = []

    for rec in st_records:
        rec_id = rec["id"]
        text = rec.get("text", "")
        st_emb = rec["st_embedding"]
        # find the corresponding USE embedding if any
        use_emb = None
        if rec_id in use_records:
            use_emb = use_records[rec_id].get("use_embedding")

        # Add to the lists
        ids.append(rec_id)
        documents.append(text)
        # store USE embedding as metadata (JSON serializable)
        md = {"source": "processed", "has_use_embedding": bool(use_emb)}
        if use_emb is not None:
            md["use_embedding"] = use_emb  # WARNING: could be large; okay for local small dataset
        metadatas.append(md)
        embeddings.append(st_emb)  # ST embedding will be used by Chroma for similarity search

    # Upsert into Chroma
    collection.upsert(ids=ids, documents=documents, metadatas=metadatas, embeddings=embeddings)

    # Persist the DB to disk (Chroma will write to CHROMA_DB)
    client.persist()
    print(f"Upserted {len(ids)} items into Chroma at {CHROMA_DB}")

if __name__ == "__main__":
    ingest_chroma()
