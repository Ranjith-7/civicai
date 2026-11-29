from retriever import hybrid_search

question = (
    "What is the compliance deadline mentioned in "
    "the GCC construction and demolition waste guidelines?"
)

results = hybrid_search(
    question,
    k=5,
    vector_k=20,
    bm25_k=20
)

for i, (doc, score) in enumerate(results, start=1):

    print(f"\n{'=' * 50}")
    print("RESULT:", i)
    print("RRF SCORE:", round(score, 5))
    print("SOURCE:", doc.metadata.get("source"))
    print("PAGE:", doc.metadata.get("page"))
    print("START INDEX:", doc.metadata.get("start_index"))
    print("CONTENT:")
    print(doc.page_content)