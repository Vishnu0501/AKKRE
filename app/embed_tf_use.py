"""
app/embed_tf_use.py
Compute Universal Sentence Encoder (TF) embeddings for all chunks in data/processed/processed.txt
Saves results to data/processed/embeddings_tf_use.json

Run:
    python -m app.embed_tf_use
"""

import json
from pathlib import Path
from app.config import DATA_PROCESSED
import numpy as np

# we import tensorflow_hub lazily (may slow the first import)
import tensorflow_hub as hub
import tensorflow as tf

processed_path = Path(DATA_PROCESSED) / "processed.txt"
out_path = Path(DATA_PROCESSED) / "embeddings_tf_use.json"

# Load USE model from TF Hub (this downloads on first run)
# NOTE: this can take a little time and uses CPU/GPU depending on your TF install
USE_HUB_URL = "https://tfhub.dev/google/universal-sentence-encoder/4"
_use_model = None  # we'll load on first use

def get_use_model():
    global _use_model
    if _use_model is None:
        # load the model (cached by TF)
        _use_model = hub.load(USE_HUB_URL)
    return _use_model

def load_chunks(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Processed file not found at {path}")
    raw = path.read_text(encoding="utf-8")
    chunks = [c.strip() for c in raw.split("---") if c.strip()]
    return chunks

def embed_and_save():
    chunks = load_chunks(processed_path)
    if not chunks:
        print("No chunks found in processed file.")
        return

    model = get_use_model()
    # The USE model expects a list of strings and returns a tf.Tensor
    tf_embeddings = model(chunks)  # this is a tensor
    # Convert to numpy for serialization
    embeddings_np = np.array(tf_embeddings)

    records = []
    for i, (txt, emb) in enumerate(zip(chunks, embeddings_np)):
        records.append({
            "id": f"chunk_{i}",
            "text": txt,
            # USE embeddings are floats; convert to list for JSON
            "use_embedding": emb.astype(float).tolist()
        })

    out_path.write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {len(records)} USE embeddings to {out_path}")

if __name__ == "__main__":
    embed_and_save()
