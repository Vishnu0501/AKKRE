from fastapi import FastAPI
from pydantic import BaseModel
from chromadb import PersistentClient
import ollama
import numpy as np
import os

CHROMA_PATH = os.path.join("data", "processed", "chroma")

client = PersistentClient(path=CHROMA_PATH)
collection = client.get_or_create_collection(
    name="research_papers",
    metadata={"hnsw:space": "cosine"},
    embedding_function=None
)

app = FastAPI(title="RAG with FastAPI + Ollama")

class QueryRequest(BaseModel):
    question: str

def embed_text(text: str):
    response = ollama.embeddings(model="mxbai-embed-large", prompt=text)
    return response["embedding"]

def generate_answer(context: str, question: str):
    prompt = f"""
You are a helpful research AI assistant.

Use ONLY the given context to answer.
If the answer is not in the context, say "I don't know."

Context:
{context}

Question: {question}

Answer:
"""
    stream = ollama.generate(
        model="mistral:7b",
        prompt=prompt,
        stream=False
    )
    return stream["response"]

@app.post("/query")
async def query(req: QueryRequest):
    q_embed = embed_text(req.question)

    results = collection.query(
        query_embeddings=[q_embed],
        n_results=3,
        include=["documents", "distances"]
    )

    docs = results["documents"][0]

    if not docs:
        return {"answer": "No relevant documents found."}

    context = "\n\n".join(docs)
    answer = generate_answer(context, req.question)

    return {
        "question": req.question,
        "context": docs,
        "answer": answer
    }
