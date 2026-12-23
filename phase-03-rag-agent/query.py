import chromadb
from sentence_transformers import SentenceTransformer, CrossEncoder

client = chromadb.PersistentClient(path="chroma_db")
collection = client.get_collection("mech_docs")
model = SentenceTransformer("BAAI/bge-small-en-v1.5")
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

def search(question: str, top_k: int = 5, candidates: int = 20):
    # bge needs "Represent this sentence for searching relevant passages: " prefix
    q = f"Represent this sentence for searching relevant passages: {question}"
    q_emb = model.encode([q]).tolist()

    results = collection.query(
        query_embeddings=q_emb,
        n_results=max(candidates, top_k),
        include=["documents", "metadatas", "distances"]
    )

    docs = results["documents"][0]
    metas = results["metadatas"][0]
    dists = results["distances"][0]

    # Cross-encoder reads question + chunk together and scores relevance
    scores = reranker.predict([(question, doc) for doc in docs])
    order = sorted(range(len(docs)), key=lambda i: scores[i], reverse=True)[:top_k]

    return {
        "documents": [[docs[i] for i in order]],
        "metadatas": [[metas[i] for i in order]],
        "distances": [[dists[i] for i in order]],
    }

if __name__ == "__main__":
    import sys
    q = " ".join(sys.argv[1:]) or "What is stress and strain?"
    res = search(q)

    print(f"\nQ: {q}\n")
    for i, (doc, meta, dist) in enumerate(zip(res["documents"][0], res["metadatas"][0], res["distances"][0])):
        print(f"[{i+1}] {meta['source']} - Page {meta['page']} - distance {dist:.3f}")
        print(doc[:300].replace("\n", " ") + "...\n")