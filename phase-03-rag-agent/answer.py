import os, sys
from dotenv import load_dotenv
from groq import Groq
from query import search

load_dotenv()
groq = Groq(api_key=os.getenv("GROQ_API_KEY"))

def answer_question(question: str):
    results = search(question, top_k=5)
    chunks = results["documents"][0]
    metas = results["metadatas"][0]

    if not chunks:
        return "not found in the documents", []

    context = ""
    for i, chunk in enumerate(chunks, start=1):
        context += f"\n[{i}] {chunk}\n"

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

    sources = [
        f"[{i}] {meta.get('source')} - page {meta.get('page')}"
        for i, meta in enumerate(metas, start=1)
    ]
    answer = response.choices[0].message.content
    if answer.strip().lower() == "not found in the documents":
        return answer, []
    return answer, sources

if __name__ == "__main__":
    question = " ".join(sys.argv[1:]) or "What is bending moment?"
    answer, sources = answer_question(question)
    print("\n--- ANSWER ---")
    print(answer)
    print("\n--- SOURCES ---")
    for s in sources:
        print(s)