
import os
import json

from groq import Groq
from dotenv import load_dotenv

load_dotenv()

client = Groq(
    api_key=os.getenv("Groq_api_key")
)

def analyze_complaint(complaint):

    prompt = f"""
    You are an AI public grievance analyzer.

    Analyze this citizen complaint:

    {complaint}

    Return valid JSON with these fields:

    category
    summary
    location
    duration
    priority
    sentiment
    department
    recommended_action

    Rules:
    - Do not invent missing information.
    - Use Unknown for unavailable information.
    - Do not invent government policies.
    - Recommendations are not official decisions.
    """

    response = client.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=[
            {
                "role": "system",
                "content": "Return only valid JSON."
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0.1
    )

    result = response.choices[0].message.content

    return json.loads(result)


if __name__ == "__main__":

    complaint = """
    There has been no water supply in our street
    for the past three days. Several families are affected.
    """

    result = analyze_complaint(complaint)

    print(json.dumps(result, indent=4))
