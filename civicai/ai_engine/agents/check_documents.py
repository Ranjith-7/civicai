import pymupdf
from pathlib import Path

DOCUMENT_DIR = Path("civicai/Knowledge Docs/raw docs")

for file_path in DOCUMENT_DIR.glob("*.pdf"):

    print("\nDocument:", file_path.name)

    pdf = pymupdf.open(file_path)

    print("Pages:", len(pdf))

    total_chars = 0

    for page in pdf:
        text = page.get_text("text")
        total_chars += len(text.strip())

    print("Extracted characters:", total_chars)

    if total_chars == 0:
        print("WARNING: This PDF may be scanned and require OCR.")
    else:
        print("Text extraction successful.")

    pdf.close()