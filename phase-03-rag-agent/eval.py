import json
import chromadb
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")
client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_collection("mech_docs")

with open("eval_questions.json") as f:
    questions = json.load(f)

hits = 0
for item in questions:
    q_emb = model.encode([item["question"]]).tolist()
    results = collection.query(query_embeddings=q_emb, n_results=8)
    chunks = results["documents"][0]

    found_at = None
    for i, chunk in enumerate(chunks, start=1):
        if item["keyword"].lower() in chunk.lower():
            found_at = i
            break

    if found_at:
        hits += 1
        print(f"HIT  rank {found_at}  {item['question']}")
    else:
        print(f"MISS           {item['question']}")
        metas = results["metadatas"][0]
        for i, (chunk, meta) in enumerate(zip(chunks, metas), start=1):
            print(f" [{i}] {meta['source']} p.{meta['page']}: {chunk[:150]!r}")

print(f"\nHit@8: {hits}/{len(questions)} = {hits/len(questions):.0%}")
