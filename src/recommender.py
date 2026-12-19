import pandas as pd
import numpy as np
import os

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from sklearn.metrics.pairwise import cosine_similarity


os.makedirs("reports", exist_ok=True)


# ==========================
# Load Data
# ==========================

ratings = pd.read_csv(
    "data/interactions.csv"
)


print(ratings.head())


# ==========================
# Matrix Sparsity
# ==========================

num_users = ratings["user_id"].nunique()
num_restaurants = ratings["restaurant_id"].nunique()

total_possible = num_users * num_restaurants

sparsity = 1 - (len(ratings) / total_possible)


print("\nUsers:", num_users)
print("Restaurants:", num_restaurants)
print("Sparsity:", sparsity)



# ==========================
# Train Test Split
# ==========================

train, test = train_test_split(
    ratings,
    test_size=0.20,
    random_state=42
)



# ==========================
# Build User Restaurant Matrix
# ==========================

matrix = train.pivot_table(
    index="user_id",
    columns="restaurant_id",
    values="rating"
)



global_mean = train["rating"].mean()


user_means = matrix.mean(axis=1)


centered = matrix.sub(
    user_means,
    axis=0
)


centered = centered.fillna(0)



# ==========================
# Item Similarity
# ==========================

item_similarity = cosine_similarity(
    centered.T
)


item_similarity = pd.DataFrame(
    item_similarity,
    index=centered.columns,
    columns=centered.columns
)



# ==========================
# Prediction Function
# ==========================

def predict_rating(user, restaurant, train_matrix, similarity, means):


    # cold start user

    if user not in train_matrix.index:
        return global_mean


    user_ratings = train_matrix.loc[user]


    if restaurant not in similarity.columns:
        return means[user]


    rated_items = user_ratings.dropna().index


    neighbours = []


    for item in rated_items:

        if item == restaurant:
            continue


        sim = similarity.loc[item, restaurant]


        if sim > 0:

            neighbours.append(
                (
                    item,
                    sim
                )
            )


    if len(neighbours)==0:
        return means[user]


    neighbours = sorted(
        neighbours,
        key=lambda x: (-x[1], x[0])
    )


    neighbours = neighbours[:10]


    numerator = 0
    denominator = 0


    for item,sim in neighbours:

        centred_rating = (
            train_matrix.loc[user,item]
            -
            means[user]
        )


        numerator += sim * centred_rating

        denominator += abs(sim)



    if denominator == 0:
        return means[user]


    return (
        means[user]
        +
        numerator/denominator
    )



# ==========================
# RMSE Evaluation
# ==========================


actual=[]
global_pred=[]
item_pred=[]


for _,row in test.iterrows():

    user=row["user_id"]
    restaurant=row["restaurant_id"]
    rating=row["rating"]


    actual.append(rating)


    global_pred.append(
        global_mean
    )


    item_pred.append(
        predict_rating(
            user,
            restaurant,
            matrix,
            item_similarity,
            user_means
        )
    )



global_rmse=np.sqrt(
    mean_squared_error(
        actual,
        global_pred
    )
)


item_rmse=np.sqrt(
    mean_squared_error(
        actual,
        item_pred
    )
)



print("\nRMSE Results")
print("================")
print(
    "Global Mean RMSE:",
    global_rmse
)

print(
    "Item Based RMSE:",
    item_rmse
)



# ==========================
# Final Refit on Full Data
# ==========================


full_matrix = ratings.pivot_table(
    index="user_id",
    columns="restaurant_id",
    values="rating"
)


full_means = full_matrix.mean(axis=1)


full_centered = full_matrix.sub(
    full_means,
    axis=0
).fillna(0)


full_similarity = pd.DataFrame(
    cosine_similarity(
        full_centered.T
    ),
    index=full_centered.columns,
    columns=full_centered.columns
)



# ==========================
# Recommendation Function
# ==========================

def recommend(user, top_n=5):


    already_rated=set(
        ratings[
            ratings.user_id==user
        ]["restaurant_id"]
    )


    predictions=[]


    for restaurant in full_matrix.columns:


        if restaurant in already_rated:
            continue


        pred=predict_rating(
            user,
            restaurant,
            full_matrix,
            full_similarity,
            full_means
        )


        predictions.append(
            (
                restaurant,
                round(pred,6)
            )
        )


    predictions=sorted(
        predictions,
        key=lambda x:(-x[1],x[0])
    )


    return predictions[:top_n]



# ==========================
# Top 5 Recommendations
# ==========================

recommendations=[]


for user in [1,2,3]:

    rec=recommend(user)


    print(
        "\nUser",
        user
    )

    print(rec)


    for r,p in rec:

        recommendations.append(
            [
                user,
                r,
                p
            ]
        )



pd.DataFrame(
    recommendations,
    columns=[
        "user_id",
        "restaurant_id",
        "predicted_rating"
    ]
).to_csv(
    "reports/recommendations.csv",
    index=False
)



print("\nRecommender completed")