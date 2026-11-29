import os
from pathlib import Path
from dotenv import load_dotenv
from groq import Groq
from ai_engine.rag.retriever import (
    hybrid_search,
    load_vector_database,
    rerank_documents
)

# Get CivicAI project root directory
BASE_DIR = Path(__file__).resolve().parents[2]

# Explicitly load .env from CivicAI root
ENV_PATH = BASE_DIR / ".env"
load_dotenv(dotenv_path=ENV_PATH)

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")

if not GROQ_API_KEY:
    raise ValueError(f"GROQ_API_KEY is missing. Checked: {ENV_PATH}")

client = Groq(api_key=GROQ_API_KEY)

# Load ChromaDB
vector_db = load_vector_database()


def retrieve_context(question, k=5):

    # Step 1: Retrieve 20 candidate chunks
    candidates = hybrid_search(
        question,
        k=20,
        vector_k=30,
        bm25_k=30,
        vector_weight=0.3,
        bm25_weight=0.7
    )

    # Step 2: Rerank candidates
    results = rerank_documents(
        query=question,
        candidates=candidates,
        top_k=k
    )

    # Step 3: Build context and source references
    context_parts = []
    sources = []

    for i, (doc, score) in enumerate(results, start=1):

        context_parts.append(
            f"[{i}]\n{doc.page_content}"
        )

        sources.append({
            "id": i,
            "source": doc.metadata.get("source"),
            "page": doc.metadata.get("page"),
            "start_index": doc.metadata.get("start_index"),
            "score": score
        })

    context = "\n\n".join(context_parts)

    return context, sources


def generate_rag_response(question, context=None, sources=None):

    # Step 1: Retrieve only if context was not provided
    if context is None or sources is None:
        context, sources = retrieve_context(
            question,
            k=10
        )

    if not context.strip():
        return {
            "question": question,
            "answer": "No relevant documents were found.",
            "sources": []
        }

    # Keep the rest of your existing Groq prompt,
    # API call and response-generation code here.

    # Step 2: Define the RAG prompt
    
    system_prompt = """
You are CivicAI, an AI assistant supporting public grievance
management in Chennai.

Answer questions using ONLY the supplied document context.

STRICT RULES:

1. Read all retrieved context before answering.
2. Search the supplied context for dates, deadlines,
   amounts, names, rules and other specific facts.
3. If the answer is explicitly present in ANY retrieved
   chunk, you MUST provide it.
4. Do not say information is missing if it appears
   anywhere in the supplied context.
5. Do not ignore relevant chunks just because another
   chunk from the same document is ranked higher.
6. Do not invent policies, dates, penalties or procedures.
7. Preserve the original meaning of government documents.
8. Cite the correct source ID for every factual claim.
9. If the answer genuinely is not present, clearly say
   that the supplied documents do not specify it.
10. Recommendations are informational, not official
    government decisions.
"""

    user_prompt = f"""
    CITIZEN QUESTION:

    {question}

    RETRIEVED GOVERNMENT DOCUMENTS:

    {context}

    Provide a concise answer based on the evidence.
    Include source citations in your answer.
    """

    # Step 3: Send context to Groq
    response = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": user_prompt
            }
        ],
        temperature=0.1,
        max_completion_tokens=1200
    )

    answer = response.choices[0].message.content

    # Step 4: Return answer and source metadata
    return {
        "question": question,
        "answer": answer,
        "sources": sources
    }


if __name__ == "__main__":

    question = """
    According to the GCC guidelines, what alternative
    materials can residents use to construct temporary
    ramps, and what conditions must they follow?
    """

    result = generate_rag_response(question)

    print("\n========== CIVICAI RAG RESPONSE ==========")

    print("\nQuestion:")
    print(result["question"])

    print("\nGenerated Answer:")
    print(result["answer"])

    print("\nRetrieved Sources:")

    for source in result["sources"]:
        print(
            f"\n[{source['id']}] "
            f"{source['source']} | "
            f"Page: {source['page']} | "
            f"RRF Score: {source['score']:.5f}"
    )