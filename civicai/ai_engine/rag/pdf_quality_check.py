from pathlib import Path
import pymupdf

BASE_DIR = Path(__file__).resolve().parents[2]
DOCUMENT_DIR = BASE_DIR / "Knowledge Docs/raw docs"


def check_pdf_quality():

    for pdf_path in DOCUMENT_DIR.glob("*.pdf"):

        print("\n" + "=" * 60)
        print("FILE:", pdf_path.name)

        doc = pymupdf.open(pdf_path)

        for page_number, page in enumerate(doc, start=1):

            text = page.get_text("text")

            total_chars = len(text)
            valid_chars = sum(
                char.isalnum() for char in text
            )

            quality_ratio = (
                valid_chars / total_chars
                if total_chars > 0 else 0
            )

            print(f"\nPage: {page_number}")
            print("Total characters:", total_chars)
            print("Alphanumeric characters:", valid_chars)
            print("Quality ratio:", round(quality_ratio, 2))

            if quality_ratio < 0.30:
                print("WARNING: Poor text extraction")

            else:
                print("Text extraction looks reasonable")

        doc.close()


if __name__ == "__main__":
    check_pdf_quality()