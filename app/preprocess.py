import os,sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from app.config import DATA_RAW, DATA_PROCESSED
from langchain_text_splitters import RecursiveCharacterTextSplitter


def load_raw_documents():
    docs_path = os.path.join(DATA_RAW, "sample_docs")
    docs = []
    for file in os.listdir(docs_path):
        if file.endswith(".txt"):
            with open(os.path.join(docs_path, file), "r", encoding="utf-8") as f:
                docs.append(f.read())
    return docs


def preprocess():
    docs = load_raw_documents()
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = []
    for doc in docs:
        chunks.extend(splitter.split_text(doc))

    os.makedirs(DATA_PROCESSED, exist_ok=True)
    with open(os.path.join(DATA_PROCESSED, "processed.txt"), "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(c + "\n---\n")

    print("Processed and saved.")


if __name__ == "__main__":
    preprocess()