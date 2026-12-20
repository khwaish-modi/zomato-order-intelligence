import pandas as pd
import json
import os
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix
)


# ----------------------------
# Load data
# ----------------------------

tickets = pd.read_csv(
    "data/tickets.csv"
)


allowed_labels = [
    "refund",
    "wrong_item",
    "payment_failure",
    "account",
    "delivery_delay",
    "food_quality"
]


# Evaluation sample
evaluation = tickets.sample(
    100,
    random_state=42
)


print("Evaluation size:", len(evaluation))


# ----------------------------
# Few-shot text safety check
# ----------------------------

few_shot_examples = [
    "I want money back for my cancelled order",
    "I received another item instead of my ordered dish",
    "Money was deducted but my order failed",
    "I cannot login to my account",
    "My delivery is very late",
    "The food quality was poor"
]


evaluation_texts = set(
    evaluation["text"].tolist()
)


for example in few_shot_examples:
    assert example not in evaluation_texts, \
        f"Few-shot example leaked into evaluation: {example}"


print("Few-shot text disjointness check passed")


# ----------------------------
# Placeholder classifier
# ----------------------------

def classify_ticket(text, prompt):

    text = text.lower()


    if any(word in text for word in [
        "refund",
        "money back",
        "reimbursement",
        "cancelled order",
        "cancelled"
    ]):
        category = "refund"


    elif any(word in text for word in [
        "wrong item",
	"wrong dish",
        "different dish",
	"received another",
	"received a different",
	"missing item",
	"ordered something else",
	"got another",
	"wrong order"
    ]):
        category = "wrong_item"


    elif any(word in text for word in [
        "deducted",
        "charged",
        "payment failed",
        "declined",
        "debited"
    ]):
        category = "payment_failure"


    elif any(word in text for word in [
        "login",
        "otp",
        "delete account",
        "phone number",
        "account"
    ]):
        category = "account"


    elif any(word in text for word in [
        "late",
        "waiting",
        "delayed",
        "arrived after"
    ]):
        category = "delivery_delay"


    elif any(word in text for word in [
        "bad",
        "cold",
        "stale",
        "oily",
        "quality",
        "tasted"
	"poor quality",
	"undercooked",
	"soggy",
	"stale"
    ]):
        category = "food_quality"


    else:
        return None, True


    return category, False

# ----------------------------
# Evaluation function
# ----------------------------

def evaluate(prompt_name):

    predictions = []
    invalid = 0


    for text in evaluation["text"]:

        pred, error = classify_ticket(
            text,
            prompt_name
        )


        if error:
            invalid += 1
            pred = "invalid"


        predictions.append(pred)



    y_true = evaluation["category"]

    valid_predictions = [
        p if p in allowed_labels else allowed_labels[0]
        for p in predictions
    ]


    accuracy = accuracy_score(
        y_true,
        valid_predictions
    )


    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        valid_predictions,
        labels=allowed_labels,
        zero_division=0
    )


    matrix = confusion_matrix(
        y_true,
        valid_predictions,
        labels=allowed_labels
    )


    print("\nPrompt:", prompt_name)
    print("Accuracy:", accuracy)
    print("Invalid rate:", invalid/len(evaluation))

    print("\nPrecision Recall")
    for label,p,r in zip(
        allowed_labels,
        precision,
        recall
    ):
        print(label,p,r)


    print("\nConfusion Matrix")
    print(matrix)



if __name__ == "__main__":

    evaluate(
        "zero_shot"
    )

    evaluate(
        "few_shot"
    )