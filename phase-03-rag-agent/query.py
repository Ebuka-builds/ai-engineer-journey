import chromadb
from sentence_transformers import SentenceTransformer

client = chromadb.PersistentClient(path="chroma_db")
collection = client.get_collection("mech_docs")
model = SentenceTransformer("BAAI/bge-small-en-v1.5")

def search(question: str, top_k: int = 5):
    # bge needs "Represent this sentence for searching relevant passages: " prefix
    q = f"Represent this sentence for searching relevant passages: {question}"
    q_emb = model.encode([q]).tolist()

    results = collection.query(
        query_embeddings=q_emb,
        n_results=top_k,
        include=["documents", "metadatas", "distances"]
    )
    return results

if __name__ == "__main__":
    import sys
    q = " ".join(sys.argv[1:]) or "What is stress and strain?"
    res = search(q)

    print(f"\nQ: {q}\n")
    for i, (doc, meta, dist) in enumerate(zip(res["documents"][0], res["metadatas"][0], res["distances"][0])):
        print(f"[{i+1}] {meta['source']} - Page {meta['page']} - distance {dist:.3f}")
        print(doc[:300].replace("\n", " ") + "...\n")
