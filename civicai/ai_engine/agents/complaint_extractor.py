import os
import json

from enum import Enum
from typing import Optional

from dotenv import load_dotenv
from groq import Groq
from pydantic import BaseModel, Field, ValidationError

load_dotenv()

client = Groq(api_key=os.getenv("GROQ_API_KEY"))
MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")


# Categories based on our current public 311 dataset.
class ComplaintCategory(str, Enum):
    DIRTY_CONDITIONS = "Dirty Conditions"
    ILLEGAL_PARKING = "Illegal Parking"
    NOISE_RESIDENTIAL = "Noise - Residential"
    NOISE_STREET = "Noise - Street/Sidewalk"
    RODENT = "Rodent"
    SEWER = "Sewer"
    STREET_CONDITION = "Street Condition"
    STREET_LIGHT = "Street Light Condition"
    TRAFFIC_SIGNAL = "Traffic Signal Condition"
    WATER_SYSTEM = "Water System"
    UNCLEAR = "Unclear"


class ComplaintPriority(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class Sentiment(str, Enum):
    POSITIVE = "positive"
    NEUTRAL = "neutral"
    NEGATIVE = "negative"


class ComplaintExtraction(BaseModel):
    summary: str
    category: ComplaintCategory
    priority: ComplaintPriority
    sentiment: Sentiment

    location: Optional[str]
    duration: Optional[str]
    affected_people: Optional[str]

    immediate_safety_risk: bool
    needs_human_review: bool
    clarification_question: Optional[str]

    classification_confidence: float = Field(ge=0, le=1)


# Strict JSON Schema: all properties are required.
# Use null when the complaint does not provide a value.
COMPLAINT_SCHEMA = {
    "type": "object",
    "properties": {
        "summary": {"type": "string"},
        "category": {
            "type": "string",
            "enum": [
                "Dirty Conditions",
                "Illegal Parking",
                "Noise - Residential",
                "Noise - Street/Sidewalk",
                "Rodent",
                "Sewer",
                "Street Condition",
                "Street Light Condition",
                "Traffic Signal Condition",
                "Water System",
                "Unclear"
            ]
        },
        "priority": {
            "type": "string",
            "enum": ["low", "medium", "high", "critical"]
        },
        "sentiment": {
            "type": "string",
            "enum": ["positive", "neutral", "negative"]
        },
        "location": {"type": ["string", "null"]},
        "duration": {"type": ["string", "null"]},
        "affected_people": {"type": ["string", "null"]},
        "immediate_safety_risk": {"type": "boolean"},
        "needs_human_review": {"type": "boolean"},
        "clarification_question": {"type": ["string", "null"]},
        "classification_confidence": {"type": "number"}
    },
    "required": [
        "summary",
        "category",
        "priority",
        "sentiment",
        "location",
        "duration",
        "affected_people",
        "immediate_safety_risk",
        "needs_human_review",
        "clarification_question",
        "classification_confidence"
    ],
    "additionalProperties": False
}


SYSTEM_PROMPT = """
You are CivicAI, an assistant that extracts information from public complaints.

Your job is to extract facts explicitly stated or strongly supported by the complaint.

Rules:
1. Select exactly one category from the provided categories.
2. If the category cannot reasonably be determined, select "Unclear".
3. Never invent a location, duration, affected person count, or other fact.
4. Use null when information is not provided.
5. Classify sentiment based on the citizen's expressed tone.
6. Assess priority based on the described impact and urgency.
7. Mark immediate_safety_risk true when there is a credible immediate
   threat to people's safety.
8. Set needs_human_review true for safety risks, critical complaints,
   unclear classifications, or cases needing human judgement.
9. If important information is missing or the category is ambiguous,
   provide a short clarification_question. Otherwise use null.
10. classification_confidence must be between 0 and 1.
11. Do not claim that an official department has accepted or resolved
    the complaint.
12. Your output is an assessment for human review, not an official decision.

Noise - Residential refers to noise from a residential setting.
Noise - Street/Sidewalk refers to noise in a public street or sidewalk.
If the complaint does not provide enough context to distinguish them,
choose "Unclear" and ask for clarification.

Priority classification rules:

LOW:
Minor issue with little impact and no urgency.

MEDIUM:
Normal complaint requiring attention but without
significant safety or public impact.

HIGH:
Issue affecting public infrastructure, multiple people,
or causing significant inconvenience.

CRITICAL:
Immediate or credible serious safety threat,
such as a dangerous road hazard, exposed electrical wire,
major flooding, or a missing manhole cover.

Do not classify a complaint as critical simply because
the citizen uses words such as "urgent" or "immediately".

Prioritize the actual described risk and impact.
When uncertain, choose high and request human review.
"""


def extract_complaint(complaint_text: str) -> ComplaintExtraction:
    if not complaint_text or not complaint_text.strip():
        raise ValueError("Complaint text cannot be empty.")

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": complaint_text}
        ],
        response_format={
            "type": "json_schema",
            "json_schema": {
                "name": "civicai_complaint",
                "strict": True,
                "schema": COMPLAINT_SCHEMA
            }
        },
        temperature=0.1,
        max_completion_tokens=1000
    )

    content = response.choices[0].message.content

    if not content:
        raise ValueError("The model returned an empty response.")

    # Validate the JSON against our Pydantic model.
    return ComplaintExtraction.model_validate_json(content)


# Step 1: Department mapping
DEPARTMENT_MAPPING = {
    "Dirty Conditions": "Sanitation Department",
    "Illegal Parking": "Traffic Management",
    "Noise - Residential": "Noise Control / Public Safety",
    "Noise - Street/Sidewalk": "Noise Control / Public Safety",
    "Rodent": "Public Health / Pest Control",
    "Sewer": "Water and Sewerage Department",
    "Street Condition": "Roads and Infrastructure Department",
    "Street Light Condition": "Street Lighting Department",
    "Traffic Signal Condition": "Traffic Management",
    "Water System": "Water Supply Department",
    "Unclear": "Manual Review Required"
}


# Step 2: Function definition
def get_suggested_department(category):
    return DEPARTMENT_MAPPING.get(
        category.value,
        "Manual Review Required"
    )


if __name__ == "__main__":

    sample_complaint = """
    There is a large pothole near the bus stop on Anna Salai.
    It has been there for three days and two people nearly fell
    from their bikes. Please repair it immediately.
    """

    try:
        result = extract_complaint(sample_complaint)

        print("\nCIVICAI COMPLAINT EXTRACTION")

        print(
            json.dumps(
                result.model_dump(mode="json"),
                indent=4
            )
        )

        print(
            "Suggested department:",
            get_suggested_department(result.category)
        )

    except ValidationError as error:
        print("Validation Error:", error)

    except Exception as error:
        print("Error:", error)

# Step 3: Main execution
if __name__ == "__main__":

    result = extract_complaint(sample_complaint)

    print("Summary:", result.summary)
    print("Category:", result.category.value)
    print(
        "Suggested department:",
        get_suggested_department(result.category)
    )
    print("Priority:", result.priority.value)
    print("Needs human review:", result.needs_human_review)


if __name__ == "__main__":

    result = extract_complaint(sample_complaint)

    print("Summary:", result.summary)
    print("Category:", result.category.value)

    print(
        "Suggested department:",
        get_suggested_department(result.category)
    )

    print("Priority:", result.priority.value)
    print("Needs human review:", result.needs_human_review)