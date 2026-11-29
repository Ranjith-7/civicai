import re

from rank_bm25 import BM25Okapi
from langchain_core.documents import Document
from pathlib import Path

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

from functools import lru_cache
from sentence_transformers import CrossEncoder


BASE_DIR = Path(__file__).resolve().parents[2]

VECTOR_DIR = BASE_DIR / "vectorstore"

COLLECTION_NAME = "civicai_knowledge"

EMBEDDING_MODEL = (
    "sentence-transformers/"
    "paraphrase-multilingual-MiniLM-L12-v2"
)



from functools import lru_cache

@lru_cache(maxsize=1)
def load_vector_database():

    print("Loading embedding model and ChromaDB...")

    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )

    vector_db = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(VECTOR_DIR)
    )

    return vector_db

RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


@lru_cache(maxsize=1)
def load_reranker():

    print("Loading Cross-Encoder model...")

    return CrossEncoder(
        RERANKER_MODEL,
        max_length=512
    )


def rerank_documents(query, candidates, top_k=5):

    if not candidates:
        return []

    reranker = load_reranker()

    pairs = [
        [query, doc.page_content]
        for doc, rrf_score in candidates
    ]

    scores = reranker.predict(pairs)

    ranked_results = sorted(
        zip(candidates, scores),
        key=lambda item: float(item[1]),
        reverse=True
    )

    return [
        (doc, float(score))
        for ((doc, rrf_score), score) in ranked_results[:top_k]
    ]

def tokenize(text):
    """Convert text into lowercase word tokens."""
    return re.findall(r"\b[a-zA-Z0-9]+\b", text.lower())


def bm25_search(query, k=10):
    """Retrieve relevant document chunks using BM25 keyword search."""

    vector_db = load_vector_database()

    collection = vector_db._collection

    # Fetch all stored chunks from ChromaDB
    data = collection.get(
        limit=collection.count(),
        include=["documents", "metadatas"]
    )

    documents = data["documents"]
    metadatas = data["metadatas"]

    if not documents:
        return []

    # Tokenize all document chunks
    tokenized_documents = [
        tokenize(doc) for doc in documents
    ]

    # Build BM25 index
    bm25 = BM25Okapi(tokenized_documents)

    # Search using query keywords
    tokenized_query = tokenize(query)
    scores = bm25.get_scores(tokenized_query)

    # Get top-k document indices
    ranked_indices = sorted(
        range(len(scores)),
        key=lambda i: scores[i],
        reverse=True
    )[:k]

    results = []

    for index in ranked_indices:
        if scores[index] <= 0:
            continue

        doc = Document(
            page_content=documents[index],
            metadata=metadatas[index]
        )

        results.append((doc, float(scores[index])))

    return results


def hybrid_search(
    query,
    k=5,
    vector_k=20,
    bm25_k=20,
    vector_weight=0.3,
    bm25_weight=0.7
):

    vector_db = load_vector_database()

    vector_results = vector_db.similarity_search_with_score(
        query,
        k=vector_k
    )

    keyword_results = bm25_search(
        query,
        k=bm25_k
    )

    fused_scores = {}
    document_store = {}

    # Weighted vector ranking
    for rank, (doc, distance) in enumerate(
        vector_results,
        start=1
    ):

        doc_id = (
            doc.metadata.get("source"),
            doc.metadata.get("page"),
            doc.metadata.get("start_index")
        )

        score = vector_weight / (60 + rank)

        fused_scores[doc_id] = (
            fused_scores.get(doc_id, 0) + score
        )

        document_store[doc_id] = doc

    # Weighted BM25 ranking
    for rank, (doc, bm25_score) in enumerate(
        keyword_results,
        start=1
    ):

        doc_id = (
            doc.metadata.get("source"),
            doc.metadata.get("page"),
            doc.metadata.get("start_index")
        )

        score = bm25_weight / (60 + rank)

        fused_scores[doc_id] = (
            fused_scores.get(doc_id, 0) + score
        )

        document_store[doc_id] = doc

    ranked_results = sorted(
        fused_scores.items(),
        key=lambda item: item[1],
        reverse=True
    )

    return [
        (document_store[doc_id], score)
        for doc_id, score in ranked_results[:k]
    ]



def retrieve_documents(query, k=5):

    vector_db = load_vector_database()

    retriever = vector_db.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": k,
            "fetch_k": 20,
            "lambda_mult": 0.7
        }
    )

    results = retriever.invoke(query)

    return results


if __name__ == "__main__":

    query = """
    Construction and demolition waste is dumped
    on the footpath, blocking pedestrians.
    """

    results = retrieve_documents(query, k=5)

    print("\n========== MMR RETRIEVAL RESULTS ==========")

    for index, document in enumerate(results, start=1):

        print(f"\nResult {index}")
        print("Source:", document.metadata.get("source"))
        print("Page:", document.metadata.get("page"))

        print("Content:")
        print(document.page_content[:700])

        print("-" * 60)

if __name__ == "__main__":

    query = "What is the compliance deadline for the C&D waste guidelines?"

    results = retrieve_documents(query, k=10)

    for i, doc in enumerate(results, start=1):

        print("\n" + "=" * 60)
        print(f"RESULT {i}")

        print("SOURCE:", doc.metadata.get("source"))
        print("PAGE:", doc.metadata.get("page"))

        print("\nCONTENT:")
        print(doc.page_content)

def inspect_cnd_chunks():

    vector_db = load_vector_database()

    results = vector_db.get(
        where={
            "source": {
                "$eq": "Guidelines on the prohibition of Construction and Demolition (1).pdf"
            }
        },
        include=["documents", "metadatas"]
    )

    for index, (content, metadata) in enumerate(
        zip(results["documents"], results["metadatas"]),
        start=1
    ):

        print("\n" + "=" * 70)
        print("CHUNK:", index)
        print("PAGE:", metadata.get("page"))
        print("START INDEX:", metadata.get("start_index"))

        print("\nCONTENT:")
        print(content)


if __name__ == "__main__":
    inspect_cnd_chunks()
