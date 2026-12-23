import json
from query import search

with open("eval_questions.json") as f:
    questions = json.load(f)

hits = 0
for item in questions:
    results = search(item["question"], top_k=5)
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

print(f"\nHit@5: {hits}/{len(questions)} = {hits/len(questions):.0%}")