import json
import re
import numpy as np

from sentence_transformers import SentenceTransformer, CrossEncoder
from rank_bm25 import BM25Okapi
from sklearn.metrics.pairwise import cosine_similarity


# -------------------------
# Load documents
# -------------------------

with open(
    "data/help_center.json",
    "r"
) as f:
    docs = json.load(f)


doc_ids = []
texts = []
indexed_texts = []


for d in docs:

    doc_id = d["doc_id"]
    text = d["text"]

    doc_ids.append(doc_id)
    texts.append(text)

    indexed_texts.append(
        f"{doc_id}: {text}"
    )


# -------------------------
# Dense retrieval
# -------------------------

embedder = SentenceTransformer(
    "all-MiniLM-L6-v2"
)


doc_embeddings = embedder.encode(
    indexed_texts,
    normalize_embeddings=True
)



def dense_search(query, top_k=10):

    q_embedding = embedder.encode(
        [query],
        normalize_embeddings=True
    )


    scores = cosine_similarity(
        q_embedding,
        doc_embeddings
    )[0]


    indices = np.argsort(
        scores
    )[::-1][:top_k]


    return [
        (
            doc_ids[i],
            float(scores[i])
        )
        for i in indices
    ]



# -------------------------
# BM25 retrieval
# -------------------------

def tokenize(text):

    return re.findall(
        r"[a-z0-9]+",
        text.lower()
    )


bm25 = BM25Okapi(
    [
        tokenize(t)
        for t in indexed_texts
    ]
)



def bm25_search(query, top_k=10):

    tokens = tokenize(query)

    scores = bm25.get_scores(tokens)


    results = []


    for i,score in enumerate(scores):

        if score > 0:
            results.append(
                (
                    doc_ids[i],
                    float(score)
                )
            )


    results.sort(
        key=lambda x:x[1],
        reverse=True
    )


    return results[:top_k]



# -------------------------
# Hybrid RRF
# -------------------------

def hybrid_search(query, top_k=10):

    dense = dense_search(
        query,
        10
    )


    bm = bm25_search(
        query,
        10
    )


    scores={}

    k=60


    for rank,(doc,_) in enumerate(dense,1):

        scores[doc]=scores.get(doc,0)+1/(k+rank)


    for rank,(doc,_) in enumerate(bm,1):

        scores[doc]=scores.get(doc,0)+1/(k+rank)



    ranked=sorted(
        scores.items(),
        key=lambda x:x[1],
        reverse=True
    )


    return ranked[:top_k]



# -------------------------
# Cross encoder reranking
# -------------------------

cross_encoder = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)



def cross_encoder_search(query):

    hybrid = hybrid_search(
        query,
        10
    )


    pairs=[]


    for doc_id,_ in hybrid:

        index = doc_ids.index(doc_id)

        pairs.append(
            [
                query,
                indexed_texts[index]
            ]
        )


    scores = cross_encoder.predict(
        pairs
    )


    ranked = sorted(
        zip(
            hybrid,
            scores
        ),
        key=lambda x:x[1],
        reverse=True
    )


    return [
        (
            item[0][0],
            float(item[1])
        )
        for item in ranked
    ]



# -------------------------
# Evaluation
# -------------------------

with open(
    "data/golden_set.json",
    "r"
) as f:
    golden=json.load(f)



retrievers={

"dense":dense_search,

"bm25":bm25_search,

"hybrid":hybrid_search,

"cross_encoder":cross_encoder_search

}



for name,func in retrievers.items():

    print("\n==========")
    print(name)

    hits=0
    reciprocal=[]


    for item in golden:

        result=func(
            item["question"]
        )


        ids=[
            x[0]
            for x in result
        ]


        if item["expected_doc_id"] in ids:

            rank=ids.index(
                item["expected_doc_id"]
            )+1

            reciprocal.append(
                1/rank
            )


            if rank<=3:
                hits+=1

        else:

            reciprocal.append(0)



    print(
        "Hit Rate@3:",
        hits/len(golden)
    )


    print(
        "MRR:",
        sum(reciprocal)/len(golden)
    )