import pandas as pd
import numpy as np
import os

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA


os.makedirs("reports", exist_ok=True)


# =======================
# Load Customers Data
# =======================

customers = pd.read_csv(
    "data/customers.csv"
)


features = [
    "monthly_orders",
    "avg_order_value_inr",
    "promo_share",
    "late_night_share"
]


X = customers[features]


print(customers.head())


# =======================
# Standardisation
# =======================

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)


print("\nScaled shape:")
print(X_scaled.shape)



# =======================
# KMeans (Chosen K = 3)
# =======================

kmeans = KMeans(
    n_clusters=3,
    n_init=10,
    random_state=42
)


customers["segment"] = kmeans.fit_predict(
    X_scaled
)



print("\nCustomer Segments")
print(customers.head())



# =======================
# Segment Profiles
# =======================

profile = customers.groupby(
    "segment"
)[features].agg(
    [
        "count",
        "mean"
    ]
)


print("\nSegment Profiles")
print(profile)



# Mean values

segment_means = customers.groupby(
    "segment"
)[features].mean().reset_index()



# Segment size

segment_sizes = customers.groupby(
    "segment"
).size().reset_index(
    name="customer_count"
)



segment_profile = segment_sizes.merge(
    segment_means,
    on="segment"
)



print("\nSegment Summary")
print(segment_profile)



# =======================
# Business Interpretation
# =======================


segment_info = {

    0: {
        "name": "Premium Late-Night Customers",
        "action": "Promote late-night combos, premium offers and targeted midnight campaigns."
    },

    1: {
        "name": "Low Engagement Customers",
        "action": "Use retention campaigns and targeted discounts."
    },

    2: {
        "name": "High Value Loyal Customers",
        "action": "Provide loyalty rewards and premium experiences."
    }

}



segment_profile["segment_name"] = (
    segment_profile["segment"]
    .map(
        lambda x: segment_info[x]["name"]
    )
)



segment_profile["recommended_action"] = (
    segment_profile["segment"]
    .map(
        lambda x: segment_info[x]["action"]
    )
)



print("\nFinal Segment Profile")
print(segment_profile)



segment_profile.to_csv(
    "reports/segment_profiles.csv",
    index=False
)



# =======================
# PCA Analysis
# =======================


pca = PCA()

X_pca = pca.fit_transform(
    X_scaled
)



print("\nExplained Variance Ratio")

for i, value in enumerate(
    pca.explained_variance_ratio_,
    start=1
):
    print(
        f"PC{i}: {value:.6f}"
    )



cumulative_variance = np.cumsum(
    pca.explained_variance_ratio_
)



print("\nCumulative Variance")
print(cumulative_variance)



components_95 = (
    np.argmax(
        cumulative_variance >= 0.95
    )
    + 1
)



print(
    "\nComponents needed for 95% variance:",
    components_95
)



# =======================
# 2D PCA Coordinates
# =======================


pca_2 = PCA(
    n_components=2
)


X_pca_2 = pca_2.fit_transform(
    X_scaled
)



customers["PC1"] = X_pca_2[:,0]
customers["PC2"] = X_pca_2[:,1]



centroid_coordinates = customers.groupby(
    "segment"
)[
    ["PC1","PC2"]
].mean().reset_index()



print("\nPCA Cluster Coordinates")

print(
    centroid_coordinates
)



centroid_coordinates.to_csv(
    "reports/pca_centroids.csv",
    index=False
)



# Save final customer segmentation

customers.to_csv(
    "reports/customer_segments.csv",
    index=False
)



print("\nSaved:")
print("reports/segment_profiles.csv")
print("reports/pca_centroids.csv")
print("reports/customer_segments.csv")