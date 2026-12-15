import json
from pathlib import Path
import chromadb
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer

CHUNKS_FILE = Path("output/chunks.json")
DB_DIR = Path("chroma_db")

# 1. Use bge-small - 512 limit, fits our 450-token chunks
MODEL_NAME = "BAAI/bge-small-en-v1.5"
print(f"Loading {MODEL_NAME}...")
model = SentenceTransformer(MODEL_NAME)
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

def check_tokens(text: str):
    # Enforce Step 3.2 - if over 512, we truncate and warn
    tokens = tokenizer.encode(text)
    if len(tokens) > 512:
        print(f"WARNING: chunk {len(tokens)} tokens > 512, truncating")
        return tokenizer.decode(tokens[:512])
    return text

def main():
    chunks = json.loads(CHUNKS_FILE.read_text(encoding="utf-8"))
    print(f"Loaded {len(chunks)} chunks")

    # Persistent client - data survives restarts
    client = chromadb.PersistentClient(path=str(DB_DIR))
    # Delete old collection if re-running
    try:
        client.delete_collection("mech_docs")
    except:
        pass

    collection = client.create_collection(
        name="mech_docs",
        metadata={"hnsw:space": "cosine"}
    )

    # Prepare in batches
    ids = []
    texts = []
    metadatas = []

    for c in chunks:
        clean_text = check_tokens(c["text"])
        ids.append(c["chunk_id"])
        texts.append(clean_text)
        metadatas.append({
            "source": c["source"],
            "page": c["page"],
            "chunk_index": c["chunk_index"]
        })

    print("Embedding... this takes ~1-2 mins first time")
    embeddings = model.encode(texts, batch_size=32, show_progress_bar=True).tolist()

    collection.add(ids=ids, embeddings=embeddings, documents=texts, metadatas=metadatas)
    print(f"Done! Stored {collection.count()} chunks in {DB_DIR}")

if __name__ == "__main__":
    main()
