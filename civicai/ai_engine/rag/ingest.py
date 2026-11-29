
import os
import hashlib

import pymupdf

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma


from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]

DOCUMENT_DIR = BASE_DIR / "Knowledge Docs/raw docs"
VECTOR_DIR = BASE_DIR / "vectorstore"

COLLECTION_NAME = "civicai_knowledge"

print("Project directory:", BASE_DIR)
print("Document directory:", DOCUMENT_DIR)
print("Document folder exists:", DOCUMENT_DIR.exists())


# Local multilingual embedding model
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def load_documents():

    documents = []

    pdf_files = list(DOCUMENT_DIR.glob("*.pdf"))

    print("PDF files found:", len(pdf_files))

    for file_path in pdf_files:

        print(f"\nProcessing: {file_path.name}")

        doc = pymupdf.open(file_path)

        try:
            for page_number, page in enumerate(doc):

                if (
                    file_path.name == "Guidelines on the prohibition of Construction and Demolition (1).pdf"
                    and page_number == 0
                ):
                    print("Skipping Tamil page 1")
                    continue

                text = page.get_text("text").strip()

                if not text:
                    continue

                documents.append(
                    Document(
                        page_content=text,
                        metadata={
                            "source": file_path.name,
                            "page": page_number + 1,
                            "file_type": "pdf"
                        }
                    )
                )

        finally:
            doc.close()

    print("\nTotal extracted pages:", len(documents))

    if not documents:
        print("No documents found in raw_docs")
        return []

    return documents


def split_documents(documents):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        add_start_index=True
    )

    chunks = splitter.split_documents(documents)

    return chunks


def create_embeddings():

    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )

    return embeddings


def store_in_chromadb(chunks, embeddings):

    vector_db = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(VECTOR_DIR)
    )

    # Deterministic IDs prevent duplicate chunks
    # when the same documents are ingested again.
    ids = []

    for chunk in chunks:

        content = chunk.page_content
        metadata = chunk.metadata

        unique_text = (
            f"{metadata['source']}_"
            f"{metadata['page']}_"
            f"{metadata.get('start_index', 0)}_"
            f"{content}"
        )

        chunk_id = hashlib.sha256(
            unique_text.encode("utf-8")
        ).hexdigest()

        ids.append(chunk_id)

    vector_db.add_documents(
        documents=chunks,
        ids=ids
    )

    return vector_db


def ingest():

    print("Loading documents...")

    documents = load_documents()

    if not documents:
        print("No documents found in raw_docs.")
        return

    print("Documents loaded:", len(documents))

    print("\nSplitting documents...")

    chunks = split_documents(documents)

    print("Total chunks:", len(chunks))

    print("\nLoading embedding model...")

    embeddings = create_embeddings()

    print("\nStoring embeddings in ChromaDB...")

    vector_db = store_in_chromadb(
        chunks,
        embeddings
    )

    print("\nIngestion completed successfully!")

    print("ChromaDB collection:", COLLECTION_NAME)
    print("Stored chunk count:", vector_db._collection.count())




if __name__ == "__main__":
    ingest()

