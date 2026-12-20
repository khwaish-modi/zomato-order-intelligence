import json
from app.retrieval import dense_search


REFUSAL = "I don't have information about that. Please contact support."


thresholds = [
    0.25,
    0.30,
    0.35,
    0.40,
    0.45,
    0.50
]


# Load golden questions
with open("data/golden_set.json", "r") as f:
    golden = json.load(f)


# Load OOS questions
with open("data/oos_questions.json", "r") as f:
    oos = json.load(f)



def answered(question, threshold):

    results = dense_search(
        question,
        top_k=1
    )


    if len(results)==0:
        return False


    similarity = results[0][1]


    if similarity < threshold:
        return False

    return True



print("\nThreshold Results")
print("-----------------")


for t in thresholds:

    golden_answered = 0

    for item in golden:

        if answered(item["question"], t):
            golden_answered += 1



    oos_refused = 0

    for item in oos:

        if not answered(item["question"], t):
            oos_refused += 1



    golden_share = golden_answered / len(golden)

    refusal_share = oos_refused / len(oos)


    combined = (
        golden_answered + oos_refused
    ) / (
        len(golden)+len(oos)
    )


    print(
        {
            "threshold":t,
            "golden_answered":golden_share,
            "oos_refused":refusal_share,
            "combined_rate":combined
        }
    )