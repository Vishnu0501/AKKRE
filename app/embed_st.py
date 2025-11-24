"""
app/embed_st.py
Compute Sentence-Transformers (PyTorch) embeddings for all chunks in data/processed/processed.txt
Saves results to data/processed/embeddings_st.json

Run:
    python -m app.embed_st
"""

import os
os.environ["USE_TF"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"


import json
from pathlib import Path
from app.config import DATA_PROCESSED, EMBED_MODEL
from sentence_transformers import SentenceTransformer

processed_path = Path(DATA_PROCESSED) / "processed.txt"
out_path = Path(DATA_PROCESSED) / "embeddings_st.json"

model = SentenceTransformer(EMBED_MODEL)

def load_chunks(path: Path):
    """
    Read the processed.txt file and return a list of chunk strings.
    We use the separator '---' that preprocess wrote.
    """
    if not path.exists():
        raise FileNotFoundError(f"Processed file not found at {path}")
    raw = path.read_text(encoding="utf-8")
    chunks = [c.strip() for c in raw.split("---") if c.strip()]
    return chunks

def embed_and_save():
    """
    - Loads the chunks
    - Computes ST embeddings (numpy arrays)
    - Serializes to JSON as list of {id, text, st_embedding}
    """
    chunks = load_chunks(processed_path)
    if not chunks:
        print("No chunks found in processed file.")
        return

    embeddings = model.encode(chunks, show_progress_bar=True, convert_to_numpy=True)

    records = []
    for i, (txt, emb) in enumerate(zip(chunks, embeddings)):
        records.append({
            "id": f"chunk_{i}",
            "text": txt,
            "st_embedding": emb.tolist()
        })

    out_path.write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {len(records)} ST embeddings to {out_path}")

if __name__ == "__main__":
    embed_and_save()
