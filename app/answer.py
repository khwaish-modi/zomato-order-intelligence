import json
from app.retrieval import dense_search


REFUSAL = "I don't have information about that. Please contact support."


# Load RAG prompt
with open("prompts/rag_answer.txt", "r", encoding="utf-8") as f:
    RAG_PROMPT = f.read()


# Load policy documents
with open("data/help_center.json", "r", encoding="utf-8") as f:
    policies = json.load(f)


# Create lookup dictionary
policy_lookup = {
    doc["doc_id"]: doc["text"]
    for doc in policies
}


# Similarity threshold
THRESHOLD = 0.35



def generate_answer(prompt):
    """
    Local model generation placeholder.

    Replace with local LLM generation code.
    """

    # temporary deterministic fallback
    return "I don't have information about that."



def answer(question):

    # Retrieve relevant documents
    results = dense_search(
        question,
        top_k=3
    )


    if len(results) == 0:
        return REFUSAL


    # results format:
    # [(doc_id, similarity), ...]

    best_similarity = results[0][1]


    # Similarity guardrail
    if best_similarity < THRESHOLD:
        return REFUSAL



    # Build context
    context_parts = []

    for doc_id, similarity in results:

        if doc_id in policy_lookup:
            context_parts.append(
                f"{doc_id}: {policy_lookup[doc_id]}"
            )


    context = "\n\n".join(context_parts)



    prompt = RAG_PROMPT.format(
        context=context,
        question=question
    )


    response = generate_answer(prompt)

    return response



if __name__ == "__main__":

    questions = [
        "How long until my cancelled order's money comes back?",
        "Do you deliver food to London?"
    ]


    for q in questions:

        print("\nQuestion:")
        print(q)

        print("Answer:")
        print(answer(q))