
from retriever import bm25_search

question = (
    "What is the compliance deadline mentioned in "
    "the GCC construction and demolition waste guidelines?"
)

results = bm25_search(question, k=5)

for i, (doc, score) in enumerate(results, start=1):

    print(f"\n{'=' * 50}")
    print("RESULT:", i)
    print("BM25 SCORE:", score)
    print("SOURCE:", doc.metadata.get("source"))
    print("PAGE:", doc.metadata.get("page"))
    print("START INDEX:", doc.metadata.get("start_index"))
    print("CONTENT:")
    print(doc.page_content)
