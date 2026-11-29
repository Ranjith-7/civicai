
import sys
from pathlib import Path
import re
import unicodedata

# Add the project root to Python's import path
BASE_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE_DIR))

from ai_engine.rag.rag_chain import (
    generate_rag_response,
    retrieve_context
)


# --------------------------------------------------
# 1. Evaluation dataset
# --------------------------------------------------

TEST_CASES = [
    {
        "question": "What is the compliance deadline mentioned in the GCC construction and demolition waste guidelines?",
        "expected_keywords": ["30 june 2025"],
        "expected_source": "Guidelines on the prohibition of Construction and Demolition (1).pdf",
        "answerable": True
    },
    {
        "question": "When must people comply with the GCC rules regarding construction waste on footpaths?",
        "expected_keywords": ["30 june 2025"],
        "expected_source": "Guidelines on the prohibition of Construction and Demolition (1).pdf",
        "answerable": True
    },
    {
        "question": "Which materials can be used as alternatives to broken bricks for temporary ramps?",
        "expected_keywords": ["wood", "steel"],
        "expected_source": "Guidelines on the prohibition of Construction and Demolition (1).pdf",
        "answerable": True
    },
    {
        "question": "What conditions must temporary ramps satisfy?",
        "expected_keywords": [
            "safely secured",
            "non-obstructive",
            "maintenance",
            "cleaning"
        ],
        "expected_source": "Guidelines on the prohibition of Construction and Demolition (1).pdf",
        "answerable": True
    },
    {
        "question": "Can broken bricks and construction waste be used to construct ramps from roads to house entrances?",
        "expected_keywords": ["broken bricks", "prohibit"],
        "expected_source": "Guidelines on the prohibition of Construction and Demolition (1).pdf",
        "answerable": True
    },
    {
        "question": "What is the exact monetary penalty for violating these GCC construction waste guidelines?",
        "expected_keywords": [],
        "expected_source": None,
        "answerable": False
    }
]

# --------------------------------------------------
# 2. Helper functions
# --------------------------------------------------

def normalize(text):
    text = unicodedata.normalize("NFKC", str(text))
    text = text.lower()

    # Normalize different hyphen and dash characters
    text = re.sub(r"[\u2010-\u2015\u2212]", "-", text)

    # Normalize whitespace
    text = re.sub(r"\s+", " ", text)

    return text.strip()

def get_answer(response):
    """
    Supports common return formats:
    - String
    - Tuple: (answer, sources)
    - Dictionary containing answer/response
    """

    if isinstance(response, str):
        return response

    if isinstance(response, tuple):
        return str(response[0])

    if isinstance(response, dict):
        return str(
            response.get("answer")
            or response.get("response")
            or response.get("output")
            or ""
        )

    return str(response)


def get_sources(context_sources):
    """
    Supports the source format used by retrieve_context().
    """

    if isinstance(context_sources, list):
        return context_sources

    return []


def check_retrieval(sources, expected_source):
    if expected_source is None:
        return None

    for source in sources:
        source_name = normalize(
            source.get("source", "")
        )

        if normalize(expected_source) in source_name:
            return True

    return False


def check_answer_keywords(answer, expected_keywords):

    if not expected_keywords:
        return None

    answer = normalize(answer)

    matched = [
        keyword
        for keyword in expected_keywords
        if normalize(keyword) in answer
    ]

    print("Matched keywords:", matched)
    print(
        "Missing keywords:",
        [
            keyword for keyword in expected_keywords
            if normalize(keyword) not in answer
        ]
    )

    return len(matched) / len(expected_keywords)


def check_refusal(answer):
    answer = normalize(answer)

    refusal_phrases = [
        "documents do not contain",
        "documents do not state",
        "documents do not specify",
        "not specified",
        "not explicitly specified",
        "no fine amount",
        "no penalty amount",
        "does not provide",
        "do not provide",
        "information is not available",
        "supplied documents do not",
        "cannot be determined from the supplied documents"
    ]

    return any(
        phrase in answer
        for phrase in refusal_phrases
    )
# --------------------------------------------------
# 3. Run evaluation
# --------------------------------------------------

def evaluate_rag():

    results = []

    retrieval_scores = []
    answer_scores = []
    refusal_scores = []

    print("\n========== CIVICAI RAG EVALUATION ==========\n")

    for index, test_case in enumerate(TEST_CASES, start=1):

        question = test_case["question"]

        print(f"\nTest Case {index}")
        print("-" * 60)
        print("Question:", question)

       
        # Retrieve documents once
        context, sources = retrieve_context(question, k=10)

        # Generate answer using the same retrieved documents
        response = generate_rag_response(
            question,
            context=context,
            sources=sources
        )

        answer = response["answer"]
        sources = response["sources"]

        # Evaluate retrieval
        retrieval_score = check_retrieval(
            sources,
            test_case["expected_source"]
        )

        # Evaluate answer keywords
        keyword_score = check_answer_keywords(
            answer,
            test_case["expected_keywords"]
        )

        # Evaluate refusal for unanswerable questions
        if not test_case["answerable"]:
            refusal_score = check_refusal(answer)
            refusal_scores.append(refusal_score)
        else:
            refusal_score = None

        if retrieval_score is not None:
            retrieval_scores.append(retrieval_score)

        if keyword_score is not None:
            answer_scores.append(keyword_score)

        print("\nGenerated Answer:")
        print(answer)

        print("\nEvaluation:")
        print("Retrieval Success:", retrieval_score)
        print("Keyword Coverage:", keyword_score)
        print("Correct Refusal:", refusal_score)

        results.append({
            "question": question,
            "retrieval_success": retrieval_score,
            "keyword_coverage": keyword_score,
            "correct_refusal": refusal_score
        })

    # --------------------------------------------------
    # 4. Calculate evaluation metrics
    # --------------------------------------------------

    def percentage(values):
        if not values:
            return 0

        return sum(values) / len(values) * 100

    print("\n\n========== FINAL EVALUATION ==========")

    print(
        "Retrieval Success Rate:",
        f"{percentage(retrieval_scores):.2f}%"
    )

    print(
        "Average Answer Keyword Coverage:",
        f"{percentage(answer_scores):.2f}%"
    )

    print(
        "Correct Refusal Rate:",
        f"{percentage(refusal_scores):.2f}%"
    )

    print("\n======================================")

    return results


if __name__ == "__main__":
    evaluate_rag()
