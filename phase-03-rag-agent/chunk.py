import json
import re
from pathlib import Path

INPUT = Path("output/parsed_pages.json")
OUTPUT = Path("output/chunks.json")

MAX_CHARS = 1200
OVERLAP = 150

def clean(text: str) -> str:
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def split_page(text: str):
    text = clean(text)
    if len(text) <= MAX_CHARS:
        return [text] if text else []

    sentences = re.split(r'(?<=[.!?])\s+', text)
    chunks = []
    current = ""

    for s in sentences:
        if len(current) + len(s) + 1 <= MAX_CHARS:
            current = (current + " " + s).strip()
        else:
            if current:
                chunks.append(current)
            current = (current[-OVERLAP:] + " " + s).strip() if current else s

    if current:
        chunks.append(current)
    return chunks

def main():
    pages = json.loads(INPUT.read_text(encoding="utf-8"))
    all_chunks = []

    for page in pages:
        source = page.get("file_name", "unknown")
        page_num = page.get("page_number", 0)
        page_text = page.get("text", "")

        for i, chunk_text in enumerate(split_page(page_text)):
            all_chunks.append({
                "chunk_id": f"{Path(source).stem}_p{page_num}_c{i}",
                "text": chunk_text,
                "source": source,
                "page": page_num,
                "chunk_index": i,
                "char_len": len(chunk_text),
            })

    OUTPUT.parent.mkdir(exist_ok=True)
    OUTPUT.write_text(json.dumps(all_chunks, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Pages: {len(pages)} -> Chunks: {len(all_chunks)}")
    print(f"Saved to {OUTPUT}")
    print("\n--- SAMPLE CHUNK ---")
    print(all_chunks[len(all_chunks)//2])

if __name__ == "__main__":
    main()
