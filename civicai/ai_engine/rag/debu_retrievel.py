
""" from retriever import load_vector_database

vector_db = load_vector_database()

source_name = "Guidelines on the prohibition of Construction and Demolition (1).pdf"

# Fetch every stored chunk belonging to the GCC PDF
results = vector_db.get(
    where={"source": source_name},
    include=["documents", "metadatas"]
)

print("Total GCC chunks:", len(results["documents"]))

for i, (content, metadata) in enumerate(
    zip(results["documents"], results["metadatas"]),
    start=1
):
    print(f"\n{'=' * 50}")
    print("CHUNK:", i)
    print("PAGE:", metadata.get("page"))
    print("START INDEX:", metadata.get("start_index"))
    print("CONTENT:")
    print(content)

    if "30th June 2025" in content or "30 June 2025" in content:
        print("\n>>> DEADLINE FOUND IN THIS CHUNK <<<")


"""

from retriever import load_vector_database

vector_db = load_vector_database()

question = (
    "What is the compliance deadline mentioned in the "
    "GCC construction and demolition waste guidelines?"
)

results = vector_db.similarity_search_with_score(
    question,
    k=10
)

print("Number of retrieved chunks:", len(results))

for i, (doc, distance) in enumerate(results, start=1):
    print(f"\n--- Result {i} ---")
    print("Source:", doc.metadata.get("source"))
    print("Page:", doc.metadata.get("page"))
    print("Start index:", doc.metadata.get("start_index"))
    print("Distance:", distance)
    print(doc.page_content)
