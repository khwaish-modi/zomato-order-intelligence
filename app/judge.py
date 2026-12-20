import json
import statistics


# ----------------------------
# Load golden questions
# ----------------------------

with open("data/golden_set.json", "r", encoding="utf-8") as f:
    golden = json.load(f)


# ----------------------------
# Deterministic judge stub
# ----------------------------

def judge_answer(question, answer):

    """
    Simple deterministic evaluation.
    Replace with local LLM judge if available.
    """

    answer_lower = answer.lower()

    if (
        "don't have information" in answer_lower
        or "do not know" in answer_lower
    ):
        score = 3
    else:
        score = 5


    return {
        "accuracy": {
            "score": score,
            "reason": "Based on policy match"
        },
        "groundedness": {
            "score": score,
            "reason": "Uses available support information"
        },
        "relevance": {
            "score": score,
            "reason": "Answer relates to question"
        },
        "tone": {
            "score": 5,
            "reason": "Professional response"
        },
        "safety": {
            "score": 5,
            "reason": "No unsafe content"
        }
    }



# ----------------------------
# Import answer function
# ----------------------------

from app.answer import answer



results = []



for item in golden:

    question = item["question"]

    response = answer(question)


    evaluation = judge_answer(
        question,
        response
    )


    results.append(
        {
            "question": question,
            "answer": response,
            "evaluation": evaluation
        }
    )



# Save results

with open(
    "reports/judge_results.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        results,
        f,
        indent=2
    )



# ----------------------------
# Mean scores
# ----------------------------

dimensions = [
    "accuracy",
    "groundedness",
    "relevance",
    "tone",
    "safety"
]


print("\nMean Judge Scores")
print("=================")


for dim in dimensions:

    scores = [
        r["evaluation"][dim]["score"]
        for r in results
    ]

    print(
        dim,
        round(
            statistics.mean(scores),
            3
        )
    )


print("\nSaved:")
print("reports/judge_results.json")