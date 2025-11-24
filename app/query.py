import os
import chromadb
from sentence_transformers import SentenceTransformer
import requests
from app.config import DATA_PROCESSED

embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

# OLLAMA local endpoint
OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "mistral:7b"


def query_ollama(prompt):
    payload = {
        "model": MODEL_NAME,
        "prompt": prompt,
        "stream": False
    }
    
    response = requests.post(OLLAMA_URL, json=payload)
    data = response.json()
    return data.get("response", "")


def query_system(user_query, k=3):
    persist_dir = os.path.join(DATA_PROCESSED, "chroma")
    client_db = chromadb.PersistentClient(path=persist_dir)

    collection = client_db.get_collection("akrre_collection")

    # embed user query
    q_emb = embedder.encode([user_query]).tolist()

    # Retrieve from Chroma
    results = collection.query(
        query_embeddings=q_emb,
        n_results=k,
        include=["documents"]
    )

    retrieved_docs = results["documents"][0]
    context = "\n\n".join(retrieved_docs)

    # Build final prompt
    prompt = f"""
You are a helpful RAG assistant.
Use ONLY the following context to answer.

Context:
{context}

Question: {user_query}

Answer:
"""

    # Generate using OLLAMA locally
    return query_ollama(prompt)


if __name__ == "__main__":
    q = input("Ask a question: ")
    print(query_system(q))
