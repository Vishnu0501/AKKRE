import chromadb
import os
from app.config import CHROMA_DB, ST_EMBED_MODEL
from sentence_transformers import SentenceTransformer

def load_chroma():
    client = chromadb.PersistentClient(path=CHROMA_DB)
    return client.get_collection("akrre_collection")

def embed_query(text: str):
    model = SentenceTransformer(ST_EMBED_MODEL)
    return model.encode([text]).tolist()

def retrieve(query: str, n_results=5):
    col = load_chroma()
    query_emb = embed_query(query)

    res = col.query(
        query_embeddings=query_emb,
        n_results=n_results,
        include=["documents", "distances"]  # FIXED
    )

    return res

if __name__ == "__main__":
    q = "What is diabetes?"
    result = retrieve(q, 3)
    print(result)
