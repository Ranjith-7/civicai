
import sys
from pathlib import Path
from typing import TypedDict, Optional, Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from langgraph.graph import StateGraph, START, END

from ai_engine.rag.rag_chain import generate_rag_response

from ai_engine.agents.complaint_extractor import (
    extract_complaint,
    get_suggested_department
)
from langgraph.types import interrupt, Command
from langgraph.checkpoint.sqlite import SqliteSaver
import sqlite3


# 1. Define the shared state
class CivicAIState(TypedDict):
    complaint_text: str

    extracted_data: Optional[dict[str, Any]]
    category: Optional[str]
    department: Optional[str]
    priority: Optional[str]

    rag_context: Optional[str]
    sources: Optional[list]

    recommendation: Optional[str]
    needs_human_review: bool

    review_status: Optional[str]
    review_reason: Optional[str]
    review_feedback: Optional[str]


# 2. Create the first node
def complaint_input_node(state: CivicAIState):
    print("Processing citizen complaint...")

    return {
        "complaint_text": state["complaint_text"]
    }

def complaint_extraction_node(state: CivicAIState):

    print("Extracting complaint information...")

    # Call your existing Groq-powered extractor
    extracted = extract_complaint(
        state["complaint_text"]
    )

    # Convert Pydantic model into a dictionary
    extracted_dict = extracted.model_dump(mode="json")

    # Identify the suggested department
    department = get_suggested_department(
        extracted.category
    )

    print("Complaint extraction completed.")

    return {
        "extracted_data": extracted_dict,
        "category": extracted.category.value,
        "department": department,
        "priority": extracted.priority.value,
        "needs_human_review": assess_safety(
                                extracted,
                                state["complaint_text"])
                            
    }

def rag_retrieval_node(state: CivicAIState):

    print("Retrieving relevant government guidelines...")

    # Use extracted complaint summary as the RAG query
    question = (
    f"Find government guidelines or procedures related to "
    f"{state['category']} complaints, specifically: "
    f"{state['extracted_data']['summary']}. "
    f"Look for road maintenance, pothole repair, safety, "
    f"and responsible department information."
)

    result = generate_rag_response(question)

    print("RAG retrieval completed.")

    return {
        "rag_context": result["answer"],
        "sources": result["sources"]
    }

def human_review_node(state: CivicAIState):

    print("Waiting for officer approval...")

    decision = interrupt({
        "message": "Complaint requires officer review.",
        "complaint": state["complaint_text"],
        "category": state["category"],
        "department": state["department"],
        "priority": state["priority"],
        "recommendation": state["recommendation"],
        "review_reason": state["review_reason"]
    })

    if decision["approved"]:
        return {
            "review_status": "approved",
            "review_feedback": decision.get("feedback", "")
        }

    return {
        "review_status": "rejected",
        "review_feedback": decision.get("feedback", "")
    }

def route_after_rag(state: CivicAIState):

    if state["needs_human_review"]:
        return "human_review"

    return "recommendation"

def recommendation_node(state: CivicAIState):

    print("Preparing complaint recommendation...")

    return {
        "recommendation": (
            "Review the reported street condition and "
            "identify the appropriate action using "
            "verified government procedures."
        ),
        "review_status": "not_required"
    }

def assess_safety(extracted, complaint_text):

    text = complaint_text.lower()

    safety_keywords = [
        "open manhole",
        "exposed wire",
        "electric shock",
        "person injured",
        "road collapsed",
        "major accident",
        "large pothole",
        "dangerous pothole",
        "flooding into homes"
    ]

    keyword_risk = any(
        keyword in text
        for keyword in safety_keywords
    )

    model_risk = (
        extracted.immediate_safety_risk
        or extracted.needs_human_review
    )

    return keyword_risk or model_risk

def prepare_recommendation_node(state: CivicAIState):

    print("Preparing complaint recommendation...")

    extracted = state["extracted_data"]

    recommendation = (
        f"Refer the reported {state['category']} complaint "
        f"at {extracted['location']} to the appropriate "
        f"department for inspection. Verify the reported "
        f"condition and determine the necessary action."
    )

    review_reason = None

    if state["needs_human_review"]:
        review_reason = (
            "Potential safety concern identified. "
            "Officer assessment is required."
        )

    return {
        "recommendation": recommendation,
        "review_reason": review_reason
    }

conn = sqlite3.connect(
    "civicai_checkpoints.db",
    check_same_thread=False
)

checkpointer = SqliteSaver(conn)

builder = StateGraph(CivicAIState)

builder.add_node("complaint_input", complaint_input_node)
builder.add_node("complaint_extraction", complaint_extraction_node)
builder.add_node("rag_retrieval", rag_retrieval_node)

builder.add_node(
    "prepare_recommendation",
    prepare_recommendation_node
)

builder.add_node("human_review", human_review_node)
builder.add_node("recommendation", recommendation_node)

builder.add_edge(START, "complaint_input")
builder.add_edge("complaint_input", "complaint_extraction")
builder.add_edge("complaint_extraction", "rag_retrieval")

# Prepare recommendation before deciding the route
builder.add_edge(
    "rag_retrieval",
    "prepare_recommendation"
)

builder.add_conditional_edges(
    "prepare_recommendation",
    route_after_rag,
    {
        "human_review": "human_review",
        "recommendation": "recommendation"
    }
)

builder.add_edge("human_review", END)
builder.add_edge("recommendation", END)

civicai_graph = builder.compile(
    checkpointer=checkpointer
)

# 5. Test the graph

if __name__ == "__main__":

    initial_state = {
        "complaint_text": (
            "There is a large pothole near Anna Nagar "
            "bus stop. It has been there for two weeks."
        ),
        "extracted_data": None,
        "category": None,
        "department": None,
        "priority": None,
        "rag_context": None,
        "sources": None,
        "recommendation": None,
        "needs_human_review": False,
        "review_status": None,
        "review_reason": None,
        "review_feedback": None
    }

    # Unique ID for this complaint workflow
    config = {
        "configurable": {
            "thread_id": "complaint-001"
        }
    }

    # First execution
    print("\nStarting CivicAI workflow...")

    result = civicai_graph.invoke(
        initial_state,
        config=config
    )

    # Check whether the workflow paused
    if result.get("__interrupt__"):

        print("\nWorkflow paused for officer approval.")

        print("\nReview information:")
        print(result["__interrupt__"])

        # Simulate officer approval
        decision = {
            "approved": True,
            "feedback": "Complaint reviewed and approved."
        }

        print("\nOfficer decision: APPROVED")

        # Resume the same workflow
        result = civicai_graph.invoke(
            Command(resume=decision),
            config=config
        )

    print("\nFinal Workflow State:")
    print(result)

    conn.close()
