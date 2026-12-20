import json
import os
import numpy as np

from sentence_transformers import SentenceTransformer
import chromadb


# -------------------------
# Load help center
# -------------------------

with open(
    "data/help_center.json",
    "r"
) as f:
    documents = json.load(f)


print("Documents:", len(documents))


# -------------------------
# Prepare indexed text
# -------------------------

texts = []
ids = []
metadatas = []


for doc in documents:

    doc_id = doc["doc_id"]
    text = doc["text"]

    indexed_text = f"{doc_id}: {text}"

    texts.append(indexed_text)

    ids.append(doc_id)

    metadatas.append(
        {
            "category": doc_id[5:7]
        }
    )


# -------------------------
# Embedding model
# -------------------------

model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)


embeddings = model.encode(
    texts,
    normalize_embeddings=True
)


embeddings = np.array(embeddings)


print(
    "Embedding shape:",
    embeddings.shape
)


# Check unit length

norms = np.linalg.norm(
    embeddings,
    axis=1
)


print(
    "Maximum norm error:",
    np.max(abs(norms-1))
)


# -------------------------
# Create Chroma DB
# -------------------------

client = chromadb.PersistentClient(
    path="chroma_db"
)


collection = client.get_or_create_collection(
    name="help_center",
    metadata={
        "hnsw:space":"cosine"
    }
)


collection.add(
    ids=ids,
    documents=texts,
    embeddings=embeddings.tolist(),
    metadatas=metadatas
)


print(
    "Collection count:",
    collection.count()
)


# -------------------------
# Length check
# -------------------------

policy_lengths = [
    len(doc["text"])
    for doc in documents
]


indexed_lengths = [
    len(text)
    for text in texts
]


print(
    "Longest policy text:",
    max(policy_lengths)
)


print(
    "Longest indexed text:",
    max(indexed_lengths)
)


# -------------------------
# Metadata query example
# Refund policies
# -------------------------

result = collection.query(
    query_texts=[
        "refund for cancelled order"
    ],
    n_results=3,
    where={
        "category":"RF"
    }
)


print("\nRefund Query Result")
print(result["ids"])