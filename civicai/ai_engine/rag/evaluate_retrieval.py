
from retriever import hybrid_search

from retrievel_metrics import (
    precision_at_k,
    recall_at_k,
    reciprocal_rank
)


def get_chunk_id(doc):
    return (
        doc.metadata.get("source"),
        doc.metadata.get("page"),
        doc.metadata.get("start_index")
    )


# Initial ground-truth dataset
TEST_CASES = [
    {
        "question": (
            "What is the compliance deadline mentioned "
            "in the GCC construction and demolition "
            "waste guidelines?"
        ),
        "relevant_chunks": [
            (
                "Guidelines on the prohibition of "
                "Construction and Demolition (1).pdf",
                2,
                796
            )
        ]
    }
]


def evaluate_retrieval():

    all_retrieved = []
    all_relevant = []

    for test_case in TEST_CASES:

        question = test_case["question"]
        relevant_ids = test_case["relevant_chunks"]

        print("\nQuestion:", question)

        results = hybrid_search(
            question,
            k=5,
            vector_k=20,
            bm25_k=20
        )

        retrieved_ids = [
            get_chunk_id(doc)
            for doc, score in results
        ]

        print("\nRetrieved chunks:")

        for rank, (doc, score) in enumerate(
            results, start=1
        ):
            print(
                f"Rank {rank}: "
                f"{get_chunk_id(doc)} | "
                f"RRF Score: {score:.5f}"
            )

        p5 = precision_at_k(
            retrieved_ids,
            relevant_ids,
            k=5
        )

        r5 = recall_at_k(
            retrieved_ids,
            relevant_ids,
            k=5
        )

        rr = reciprocal_rank(
            retrieved_ids,
            relevant_ids
        )

        print("\nMetrics:")
        print(f"Precision@5: {p5:.4f}")
        print(f"Recall@5: {r5:.4f}")
        print(f"Reciprocal Rank: {rr:.4f}")

        all_retrieved.append(retrieved_ids)
        all_relevant.append(relevant_ids)

    # MRR across all questions
    from retrievel_metrics import (
        mean_reciprocal_rank
    )

    mrr = mean_reciprocal_rank(
        all_retrieved,
        all_relevant
    )

    print("\n========== FINAL RETRIEVAL METRICS ==========")
    print(f"Mean Reciprocal Rank: {mrr:.4f}")


from retriever import hybrid_search

def compare_queries():

    queries = [
        "What is the compliance deadline mentioned in the GCC construction and demolition waste guidelines?",

        "GCC C&D waste guideline compliance deadline enforcement date",

        "What date is specified for enforcement action after the prohibition of C&D waste in road margins and footpath edges?"
    ]

    relevant_id = (
        "Guidelines on the prohibition of Construction and Demolition (1).pdf",
        2,
        796
    )

    for question in queries:

        print("\n" + "=" * 70)
        print("QUERY:", question)

        results = hybrid_search(
            question,
            k=5,
            vector_k=20,
            bm25_k=20
        )

        retrieved_ids = [
            (
                doc.metadata.get("source"),
                doc.metadata.get("page"),
                doc.metadata.get("start_index")
            )
            for doc, score in results
        ]

        for rank, (doc, score) in enumerate(results, start=1):

            chunk_id = (
                doc.metadata.get("source"),
                doc.metadata.get("page"),
                doc.metadata.get("start_index")
            )

            marker = "RELEVANT" if chunk_id == relevant_id else ""

            print(
                f"{rank}. {chunk_id} | "
                f"RRF: {score:.5f} | {marker}"
            )

        print(
            "Precision@5:",
            precision_at_k(retrieved_ids, [relevant_id], 5)
        )

        print(
            "MRR:",
            reciprocal_rank(retrieved_ids, [relevant_id])
        )


if __name__ == "__main__":
    compare_queries()


from retriever import (
    load_vector_database,
    bm25_search
)

TARGET = (
    "Guidelines on the prohibition of Construction "
    "and Demolition (1).pdf",
    2,
    796
)

QUESTION = (
    "What is the compliance deadline mentioned in "
    "the GCC construction and demolition waste guidelines?"
)


def get_chunk_id(doc):
    return (
        doc.metadata.get("source"),
        doc.metadata.get("page"),
        doc.metadata.get("start_index")
    )


def inspect_retrieval():

    print("\n========== VECTOR SEARCH ==========")

    vector_db = load_vector_database()

    vector_results = vector_db.similarity_search_with_score(
        QUESTION,
        k=10
    )

    for rank, (doc, distance) in enumerate(
        vector_results, start=1
    ):

        marker = (
            " <-- TARGET"
            if get_chunk_id(doc) == TARGET
            else ""
        )

        print(
            f"{rank}. {get_chunk_id(doc)} "
            f"| Distance: {distance:.5f}{marker}"
        )

    print("\n========== BM25 SEARCH ==========")

    keyword_results = bm25_search(
        QUESTION,
        k=10
    )

    for rank, (doc, score) in enumerate(
        keyword_results, start=1
    ):

        marker = (
            " <-- TARGET"
            if get_chunk_id(doc) == TARGET
            else ""
        )

        print(
            f"{rank}. {get_chunk_id(doc)} "
            f"| BM25: {score:.5f}{marker}"
        )


if __name__ == "__main__":
    inspect_retrieval()



if __name__ == "__main__":
    evaluate_retrieval()
