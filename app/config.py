import os
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_RAW = os.path.join(BASE_DIR, "data", "raw")
DATA_PROCESSED = os.path.join(BASE_DIR, "data", "processed")
CHROMA_DB = os.path.join(BASE_DIR, "chroma/index")
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"