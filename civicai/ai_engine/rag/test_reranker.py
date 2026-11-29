
from sentence_transformers import CrossEncoder

from retriever import hybrid_search

from retrievel_metrics import (
    precision_at_k,
    recall_at_k,
    reciprocal_rank
)


# ------------------------------------------------
# 1. Configuration
# ------------------------------------------------

MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

TARGET_CHUNK = (
    "Guidelines on the prohibition of Construction "
    "and Demolition (1).pdf",
    2,
    796
)

QUESTION = (
    "What is the compliance deadline mentioned in "
    "the GCC construction and demolition waste guidelines?"
)


# ------------------------------------------------
# 2. Load cross-encoder
# ------------------------------------------------

print("Loading Cross-Encoder model...")

reranker = CrossEncoder(
    MODEL_NAME,
    max_length=512
)


# ------------------------------------------------
# 3. Retrieve candidates
# ------------------------------------------------

print("\nRetrieving candidate chunks...")

candidates = hybrid_search(
    QUESTION,
    k=20,
    vector_k=30,
    bm25_k=30,
    vector_weight=0.3,
    bm25_weight=0.7
)


# ------------------------------------------------
# 4. Prepare query-document pairs
# ------------------------------------------------

pairs = [
    [QUESTION, doc.page_content]
    for doc, rrf_score in candidates
]


# ------------------------------------------------
# 5. Calculate cross-encoder scores
# ------------------------------------------------

print("\nCalculating reranking scores...")

scores = reranker.predict(
    pairs,
    show_progress_bar=True
)


# ------------------------------------------------
# 6. Sort candidates by reranker score
# ------------------------------------------------

reranked_results = sorted(
    zip(candidates, scores),
    key=lambda item: float(item[1]),
    reverse=True
)


# ------------------------------------------------
# 7. Display original ranking
# ------------------------------------------------

print("\n========== ORIGINAL HYBRID RANKING ==========")

for rank, (doc, rrf_score) in enumerate(
    candidates[:10],
    start=1
):

    chunk_id = (
        doc.metadata.get("source"),
        doc.metadata.get("page"),
        doc.metadata.get("start_index")
    )

    marker = " <-- TARGET" if chunk_id == TARGET_CHUNK else ""

    print(
        f"{rank}. {chunk_id} "
        f"| RRF: {rrf_score:.5f}{marker}"
    )


# ------------------------------------------------
# 8. Display reranked results
# ------------------------------------------------

print("\n========== CROSS-ENCODER RANKING ==========")

reranked_docs = []

for rank, ((doc, rrf_score), rerank_score) in enumerate(
    reranked_results,
    start=1
):

    chunk_id = (
        doc.metadata.get("source"),
        doc.metadata.get("page"),
        doc.metadata.get("start_index")
    )

    marker = " <-- TARGET" if chunk_id == TARGET_CHUNK else ""

    print(
        f"{rank}. {chunk_id} "
        f"| Reranker: {float(rerank_score):.5f}{marker}"
    )

    reranked_docs.append(doc)

print("\n========== TOP 2 CHUNK CONTENT ==========")

for rank, ((doc, rrf_score), rerank_score) in enumerate(
    reranked_results[:2],
    start=1
):
    print(f"\nRANK {rank}")
    print("Metadata:", doc.metadata)
    print("Content:")
    print(doc.page_content)
    print("-" * 70)

# ------------------------------------------------
# 9. Evaluate retrieval
# ------------------------------------------------

retrieved_ids = [
    (
        doc.metadata.get("source"),
        doc.metadata.get("page"),
        doc.metadata.get("start_index")
    )
    for doc in reranked_docs
]

relevant_ids = [TARGET_CHUNK]

print("\n========== RERANKING METRICS ==========")

print(
    "Precision@5:",
    precision_at_k(retrieved_ids, relevant_ids, k=5)
)

print(
    "Recall@5:",
    recall_at_k(retrieved_ids, relevant_ids, k=5)
)

print(
    "MRR:",
    reciprocal_rank(retrieved_ids, relevant_ids)
)

print("\n======================================")
