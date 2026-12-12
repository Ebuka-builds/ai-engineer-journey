import os, json, re
from pathlib import Path
from pypdf import PdfReader
import pdfplumber

# For OCR fallback
try:
    import pytesseract
    from pdf2image import convert_from_path
    OCR_AVAILABLE = True
except:
    OCR_AVAILABLE = False

PDF_DIR = Path("data/pdfs")
OUT_FILE = Path("output/parsed_pages.json")

def clean_text(text):
    if not text: return ""
    # Remove extra whitespace, keep structure
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()

def table_to_markdown(table):
    if not table: return ""
    # First row = header
    md = "| " + " | ".join([str(c) if c else "" for c in table[0]]) + " |\n"
    md += "| " + " | ".join(["---"] * len(table[0])) + " |\n"
    for row in table[1:]:
        md += "| " + " | ".join([str(c) if c else "" for c in row]) + " |\n"
    return md

def ocr_page(pdf_path, page_num):
    """Step 4: Only called when normal text is too short"""
    print(f"  -> OCR fallback for page {page_num+1} (little text found)")
    images = convert_from_path(str(pdf_path), first_page=page_num+1, last_page=page_num+1, dpi=300)
    return pytesseract.image_to_string(images[0])

def parse_pdf(pdf_path):
    print(f"\nParsing: {pdf_path.name}")
    pages_data = []

    # Open with both libs
    reader = PdfReader(str(pdf_path))

    with pdfplumber.open(str(pdf_path)) as pdf_plumber:
        for i, page in enumerate(reader.pages):
            # Step 1: Plain text with pypdf
            text = clean_text(page.extract_text() or "")
            method = "pypdf"

            # Step 2: Tables with pdfplumber -> Markdown
            plumber_page = pdf_plumber.pages[i]
            tables = plumber_page.extract_tables()
            if tables:
                for t in tables:
                    text += "\n\n[TABLE]\n" + table_to_markdown(t)
                method += "+pdfplumber-tables"

            # Step 4: OCR only if little/no text
            if len(text) < 100 and OCR_AVAILABLE:
                ocr_text = clean_text(ocr_page(pdf_path, i))
                if len(ocr_text) > len(text):
                    text = ocr_text
                    method = "ocr-pytesseract"

            # Step 5: One record per page
            pages_data.append({
                "file_name": pdf_path.name,
                "page_number": i + 1,  # human 1-based
                "method": method,
                "text": text,
                "char_count": len(text)
            })
            print(f"  Page {i+1}: {len(text)} chars, method={method}")

    return pages_data

def main():
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    all_pages = []
    pdfs = list(PDF_DIR.glob("*.pdf"))
    print(f"Found {len(pdfs)} PDFs")

    for pdf in pdfs:
        all_pages.extend(parse_pdf(pdf))

    with open(OUT_FILE, "w", encoding="utf-8") as f:
        json.dump(all_pages, f, indent=2, ensure_ascii=False)

    print(f"\nDONE: {len(all_pages)} pages saved to {OUT_FILE}")
    # Quick stats
    from collections import Counter
    print(Counter([p['method'] for p in all_pages]))

if __name__ == "__main__":
    main()
