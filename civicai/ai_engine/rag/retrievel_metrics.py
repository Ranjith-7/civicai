
def precision_at_k(retrieved_ids, relevant_ids, k=5):
    """
    Fraction of the top K retrieved chunks
    that are relevant.
    """

    if k <= 0:
        raise ValueError("k must be greater than zero")

    retrieved = retrieved_ids[:k]

    if not retrieved:
        return 0.0

    relevant_set = set(relevant_ids)

    relevant_count = sum(
        1 for chunk_id in retrieved
        if chunk_id in relevant_set
    )

    return relevant_count / len(retrieved)


def recall_at_k(retrieved_ids, relevant_ids, k=5):
    """
    Fraction of all known relevant chunks
    that appear in the top K results.
    """

    if k <= 0:
        raise ValueError("k must be greater than zero")

    relevant_set = set(relevant_ids)

    if not relevant_set:
        return 0.0

    retrieved = retrieved_ids[:k]

    relevant_count = sum(
        1 for chunk_id in retrieved
        if chunk_id in relevant_set
    )

    return relevant_count / len(relevant_set)


def reciprocal_rank(retrieved_ids, relevant_ids):
    """
    Reciprocal rank of the first relevant result.
    """

    relevant_set = set(relevant_ids)

    for rank, chunk_id in enumerate(retrieved_ids, start=1):

        if chunk_id in relevant_set:
            return 1 / rank

    return 0.0


def mean_reciprocal_rank(all_retrieved_ids, all_relevant_ids):
    """
    Average reciprocal rank across multiple questions.
    """

    if not all_retrieved_ids:
        return 0.0

    scores = []

    for retrieved, relevant in zip(
        all_retrieved_ids,
        all_relevant_ids
    ):
        scores.append(
            reciprocal_rank(retrieved, relevant)
        )

    return sum(scores) / len(scores)
