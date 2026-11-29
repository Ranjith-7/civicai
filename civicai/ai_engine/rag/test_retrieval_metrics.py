
from retrievel_metrics import (
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
    mean_reciprocal_rank
)

# Simulated retrieval results
retrieved_ids = ["A", "B", "C", "D", "E"]

# Known relevant chunks
relevant_ids = ["A", "C", "F"]

print("Precision@5:",
      precision_at_k(retrieved_ids, relevant_ids, k=5))

print("Recall@5:",
      recall_at_k(retrieved_ids, relevant_ids, k=5))

print("Reciprocal Rank:",
      reciprocal_rank(retrieved_ids, relevant_ids))


# Multiple questions for MRR
all_retrieved = [
    ["A", "B", "C"],
    ["B", "C", "A"],
    ["D", "E", "F"]
]

all_relevant = [
    ["A", "C"],
    ["A"],
    ["F"]
]

print(
    "Mean Reciprocal Rank:",
    mean_reciprocal_rank(all_retrieved, all_relevant)
)
