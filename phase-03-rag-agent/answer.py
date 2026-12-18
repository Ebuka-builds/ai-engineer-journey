import os, sys
import chromadb
from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import SentenceTransformer

load_dotenv()

question = " ".join(sys.argv[1:]) or "What is bending moment?"

# 1. Retrieve top 5 - same as query.py
model = SentenceTransformer("all-MiniLM-L6-v2")
client = chromadb.PersistentClient(path="chroma_db")
collection = client.list_collections()[0]  # your existing collection
print(f"Using collection: {collection.name}")

results = collection.query(
    query_embeddings=[model.encode(question).tolist()],
    n_results=5,
)

chunks = results["documents"][0]
metas = results["metadatas"][0]

if not chunks:
    print("not found in the documents")
    raise SystemExit

# 2. Number the chunks for citation
context = ""
for i, (chunk, meta) in enumerate(zip(chunks, metas), start=1):
    context += f"\n[{i}] {chunk}\n"

# 3. Ask LLM, grounded only
groq = Groq(api_key=os.getenv("GROQ_API_KEY"))

prompt = f"""Answer the question ONLY from the numbered chunks below.
Cite every claim like [1] or [2].
If the chunks do not contain the answer, reply exactly: not found in the documents
Do not use outside knowledge.

Chunks:
{context}

Question: {question}
"""

response = groq.chat.completions.create(
    model="openai/gpt-oss-120b",
    messages=[{"role": "user", "content": prompt}],
    temperature=0,
)

answer = response.choices[0].message.content
print("\n--- ANSWER ---")
print(answer)

# 4. Map [1] back to file + page
print("\n--- SOURCES ---")
for i, meta in enumerate(metas, start=1):
    print(f"[{i}] {meta.get('file_name') or meta.get('source') or meta} - page {meta.get('page') or meta.get('page_number')}")
