
from rag_chain import generate_rag_response

test_questions = [
    "What is the compliance deadline mentioned in the GCC construction and demolition waste guidelines?"
]

for index, question in enumerate(test_questions, start=1):

    print("\n" + "=" * 70)
    print(f"TEST CASE {index}")
    print("=" * 70)

    result = generate_rag_response(question)

    print("\nQUESTION:")
    print(result["question"])

    print("\nANSWER:")
    print(result["answer"])

    print("\nSOURCES:")

    sources = result["sources"]  # Extract sources from result

    for source in sources:
        print(
            f"\n[{source['id']}] "
            f"{source['source']} | "
            f"Page: {source['page']} | "
            f"Reranker Score: {source['score']:.5f}"
        )
