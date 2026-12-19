import pandas as pd
import numpy as np
import os

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import pairwise_distances


# ==========================
# Create folders
# ==========================

os.makedirs("reports", exist_ok=True)


# ==========================
# Load Customers Data
# ==========================

customers = pd.read_csv(
    "data/customers.csv"
)


print(customers.head())


# ==========================
# Select Behaviour Features
# ==========================

features = [
    "monthly_orders",
    "avg_order_value_inr",
    "promo_share",
    "late_night_share"
]


X = customers[features]


print("\nFeatures:")
print(X.head())


# ==========================
# Standardisation
# ==========================

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)


print("\nScaled shape:")
print(X_scaled.shape)



# ==========================
# Dunn Index Function
# ==========================

def dunn_index(X, labels):

    distances = pairwise_distances(X)

    clusters = np.unique(labels)


    # Maximum intra-cluster distance

    intra_cluster_distances = []

    for cluster in clusters:

        cluster_points = distances[
            np.ix_(labels == cluster, labels == cluster)
        ]

        if len(cluster_points) > 1:

            intra_cluster_distances.append(
                cluster_points.max()
            )


    max_intra = max(intra_cluster_distances)



    # Minimum inter-cluster distance

    inter_cluster_distances = []


    for i in clusters:

        for j in clusters:

            if i < j:

                cluster_distance = distances[
                    np.ix_(labels == i, labels == j)
                ]

                inter_cluster_distances.append(
                    cluster_distance.min()
                )


    min_inter = min(inter_cluster_distances)


    return min_inter / max_intra



# ==========================
# KMeans K = 2 to 7
# ==========================

results = []


for k in range(2, 8):


    kmeans = KMeans(
        n_clusters=k,
        n_init=10,
        random_state=42
    )


    labels = kmeans.fit_predict(
        X_scaled
    )


    wcss = kmeans.inertia_


    dunn = dunn_index(
        X_scaled,
        labels
    )


    results.append(
        [
            k,
            wcss,
            dunn
        ]
    )



# ==========================
# Results Table
# ==========================

result_df = pd.DataFrame(
    results,
    columns=[
        "K",
        "WCSS",
        "Dunn_Index"
    ]
)


print("\nKMeans Results")
print(result_df)



# ==========================
# Save Report
# ==========================

result_df.to_csv(
    "reports/customer_kmeans_results.csv",
    index=False
)


print(
    "\nSaved: reports/customer_kmeans_results.csv"
)