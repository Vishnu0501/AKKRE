import os
import json
import chromadb
from chromadb.config import Settings
from app.config import DATA_PROCESSED, CHROMA_DB


def load_embeddings(embed_file):
    """
    Load embeddings saved earlier from embed_st.py
    Expected key: 'st_embedding'
    """

    with open(embed_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    ids, texts, vectors = [], [], []

    for item in data:
        ids.append(item["id"])
        texts.append(item["text"])
        vectors.append(item["st_embedding"])   # FIXED ✔

    return ids, texts, vectors


def build_chroma(persist_dir, ids, texts, vectors):
    """
    Create or update a persistent Chroma collection.
    """

    client = chromadb.PersistentClient(path=persist_dir)

    collection = client.get_or_create_collection(
        name="akrre_collection",
        metadata={"hnsw:space": "cosine"},
        embedding_function=None,  # We use precomputed embeddings
    )

    print(f"Upserting {len(ids)} items into Chroma at: {persist_dir}")

    collection.upsert(
        ids=ids,
        documents=texts,
        embeddings=vectors
    )

    print("Upsert complete!")

    # Quick test query
    try:
        result = collection.query(
            query_embeddings=[vectors[0]],
            n_results=1,
            include=["documents", "distances", "metadatas"]
        )
        print("Sample query result:", result)
    except Exception as e:
        print("Warning: sample query failed:", e)


if __name__ == "__main__":
    print("Building new Chroma index...")

    embed_file = os.path.join(DATA_PROCESSED, "embeddings_st.json")

    ids, texts, vectors = load_embeddings(embed_file)

    persist_dir = os.path.join(DATA_PROCESSED, "chroma")

    # Ensure directory exists
    os.makedirs(persist_dir, exist_ok=True)

    build_chroma(persist_dir, ids, texts, vectors)

    print("Chroma index build complete.")
