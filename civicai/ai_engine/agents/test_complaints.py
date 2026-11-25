
import csv
from complaint_extractor import extract_complaint, get_suggested_department


TEST_CASES = [
    {
        "complaint": "There is a large pothole near the bus stop on Anna Salai. Two people nearly fell.",
        "expected_category": "Street Condition",
        "expected_priority": "critical"
    },
    {
        "complaint": "Water is leaking continuously from a pipeline near my house.",
        "expected_category": "Water System",
        "expected_priority": "medium"
    },
    {
        "complaint": "A sewer manhole is overflowing and dirty water is flooding the road.",
        "expected_category": "Sewer",
        "expected_priority": "high"
    },
    {
        "complaint": "Street lights are not working on our road at night.",
        "expected_category": "Street Light Condition",
        "expected_priority": "medium"
    },
    {
        "complaint": "Rats are appearing near garbage bins in our street.",
        "expected_category": "Rodent",
        "expected_priority": "medium"
    },
    {
        "complaint": "Someone has dumped garbage near the public park.",
        "expected_category": "Dirty Conditions",
        "expected_priority": "medium"
    },
    {
        "complaint": "A vehicle is illegally parked in front of a fire hydrant.",
        "expected_category": "Illegal Parking",
        "expected_priority": "high"
    },
    {
        "complaint": "The traffic signal at the main junction is not working.",
        "expected_category": "Traffic Signal Condition",
        "expected_priority": "high"
    },
    {
        "complaint": "Loud music from a neighbouring apartment is disturbing residents at midnight.",
        "expected_category": "Noise - Residential",
        "expected_priority": "medium"
    },
    {
        "complaint": "People are playing loud music on the public street late at night.",
        "expected_category": "Noise - Street/Sidewalk",
        "expected_priority": "medium"
    },
    {
        "complaint": "A large pothole has caused a motorcycle accident.",
        "expected_category": "Street Condition",
        "expected_priority": "critical"
    },
    {
        "complaint": "A water hydrant is running continuously and wasting water.",
        "expected_category": "Water System",
        "expected_priority": "medium"
    },
    {
        "complaint": "There is a missing manhole cover on a busy road.",
        "expected_category": "Sewer",
        "expected_priority": "critical"
    },
    {
        "complaint": "Multiple street lights are damaged in our residential area.",
        "expected_category": "Street Light Condition",
        "expected_priority": "high"
    },
    {
        "complaint": "A blocked sewer is causing water to enter nearby houses.",
        "expected_category": "Sewer",
        "expected_priority": "high"
    },
    {
        "complaint": "A rat infestation has been reported near a food market.",
        "expected_category": "Rodent",
        "expected_priority": "high"
    },
    {
        "complaint": "There is loud music, but I don't know whether it is coming from a house or the street.",
        "expected_category": "Unclear",
        "expected_priority": "medium"
    },
    {
        "complaint": "Please help me. There is a problem in my area.",
        "expected_category": "Unclear",
        "expected_priority": "medium"
    },
    {
        "complaint": "A broken electrical wire is hanging over a public walkway.",
        "expected_category": "Unclear",
        "expected_priority": "critical"
    },
    {
        "complaint": "Garbage has accumulated on the sidewalk and pedestrians cannot walk properly.",
        "expected_category": "Dirty Conditions",
        "expected_priority": "high"
    }
]


def run_batch_tests():

    results = []

    category_correct = 0
    priority_correct = 0
    successful_requests = 0

    for index, test in enumerate(TEST_CASES, start=1):

        print(f"\nTesting complaint {index}/{len(TEST_CASES)}")

        try:
            result = extract_complaint(test["complaint"])

            predicted_category = result.category.value
            predicted_priority = result.priority.value

            category_match = (
                predicted_category == test["expected_category"]
            )

            priority_match = (
                predicted_priority == test["expected_priority"]
            )

            category_correct += int(category_match)
            priority_correct += int(priority_match)
            successful_requests += 1

            results.append({
                "complaint": test["complaint"],
                "expected_category": test["expected_category"],
                "predicted_category": predicted_category,
                "category_correct": category_match,
                "expected_priority": test["expected_priority"],
                "predicted_priority": predicted_priority,
                "priority_correct": priority_match,
                "safety_risk": result.immediate_safety_risk,
                "human_review": result.needs_human_review,
                "department": get_suggested_department(
                    result.category
                ),
                "confidence": result.classification_confidence
            })

            print("Expected:", test["expected_category"])
            print("Predicted:", predicted_category)
            print("Priority:", predicted_priority)
            print("Safety risk:", result.immediate_safety_risk)
            print("Human review:", result.needs_human_review)

        except Exception as error:
            print("Request failed:", error)

            results.append({
                "complaint": test["complaint"],
                "expected_category": test["expected_category"],
                "predicted_category": "ERROR",
                "category_correct": False,
                "expected_priority": test["expected_priority"],
                "predicted_priority": "ERROR",
                "priority_correct": False,
                "safety_risk": None,
                "human_review": None,
                "department": None,
                "confidence": None
            })

    # Save results
    if results:
        with open(
            "civicai_test_results.csv",
            "w",
            newline="",
            encoding="utf-8"
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=results[0].keys()
            )

            writer.writeheader()
            writer.writerows(results)

    # Evaluation summary
    print("\n========== BATCH TEST SUMMARY ==========")

    print("Total complaints:", len(TEST_CASES))
    print("Successful requests:", successful_requests)

    if successful_requests:
        print(
            "Category accuracy:",
            round(category_correct / successful_requests * 100, 2),
            "%"
        )

        print(
            "Priority agreement:",
            round(priority_correct / successful_requests * 100, 2),
            "%"
        )

    print("\nResults saved to civicai_test_results.csv")


if __name__ == "__main__":
    run_batch_tests()
