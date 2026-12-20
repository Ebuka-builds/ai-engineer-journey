from rank_bm25 import BM25Okapi
import chromadb, re

client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_collection("mech_docs")

data = collection.get()
docs, metas = data["documents"], data["metadatas"]

def tokens(text):
    return re.findall(r"[a-z0-9]+", text.lower())

bm25 = BM25Okapi([tokens(d) for d in docs])

query = "What is Young's modulus?"
scores = bm25.get_scores(tokens(query))
ranked = sorted(range(len(docs)), key=lambda i: scores[i], reverse=True)

for rank, i in enumerate(ranked[:8], start=1):
    marker = " <-- DEFINITION" if "ratio of tensile stress" in docs[i].lower() else ""
    print(f"{rank}  p.{metas[i]['page']}  score {scores[i]:.2f}{marker}")
