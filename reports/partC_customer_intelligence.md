# Part C — Customer Segmentation, Anomaly Detection and Restaurant Recommendation

Three unsupervised and collaborative techniques were used to complete the intelligence layer:
customer segmentation, anomaly detection, and restaurant recommendation.

---

# 1. Customer Segmentation

Customer behaviour was analysed using the following four behavioural features:

- monthly_orders
- avg_order_value_inr
- promo_share
- late_night_share

The features were standardised using `StandardScaler` before applying K-Means clustering.

K-Means configuration:

- Initialisations: 10
- Random seed: 42
- K values tested: 2 to 7


## K-Means Evaluation

| K | WCSS | Dunn Index |
|---|---:|---:|
|2|3587.042519|0.174048|
|3|900.642647|0.334182|
|4|811.790502|0.010842|
|5|741.751326|0.013770|
|6|702.148664|0.028165|
|7|667.213076|0.028165|


## Selected Number of Clusters

K = 3 was selected because it provides a large reduction in WCSS compared with K = 2 and achieves the highest Dunn Index among all tested values. Higher values of K only provided small improvements in WCSS while cluster separation decreased significantly.

---

# 2. Segment Profiles and PCA Analysis

## Segment Profiles

| Segment | Customer Count | Monthly Orders | Avg Order Value (INR) | Promo Share | Late Night Share | Segment Name | Recommended Action |
|---|---:|---:|---:|---:|---:|---|---|
|0|338|5.075976|647.267929|0.150118|0.401598|Premium Late-Night Customers|Promote late-night combos, premium offers and targeted midnight campaigns.|
|1|842|3.063040|280.618480|0.100843|0.054454|Low Engagement Customers|Use retention campaigns and targeted discounts.|
|2|620|9.007887|421.313806|0.450790|0.097419|High Value Loyal Customers|Provide loyalty rewards and premium experiences.|

---

## PCA Analysis

PCA was performed on the four standardised behavioural features.

### Explained Variance Ratio

| Component | Explained Variance |
|---|---:|
|PC1|0.534105|
|PC2|0.404573|
|PC3|0.033699|
|PC4|0.027622|

Cumulative variance:

- PC1 + PC2 = 93.87%
- PC1 + PC2 + PC3 = 97.24%

Number of components required to retain 95% variance:

**3 components**

---

## PCA Cluster Centroid Coordinates

| Segment | PC1 | PC2 |
|---|---:|---:|
|0|1.433960|2.230463|
|1|-1.510578|0.039807|
|2|1.269723|-1.270023|

### PCA Limitation

PCA reduces dimensionality by creating linear combinations of features, which may remove some important behavioural information. It may also fail to capture complex non-linear relationships between customer behaviours.

---

# 3. Anomaly Detection

Anomaly detection was performed using `orders_cleaned.csv`, which contains the cleaned orders created by combining the training and test orders.

Missing numeric values were imputed using the median before applying anomaly detection methods.

Three anomaly detection approaches were evaluated:

1. Z-score rule on `order_value_inr` with absolute z-score greater than 3.
2. Interquartile Range (IQR) rule on `order_value_inr`.
3. Isolation Forest on multiple order behaviour features.

Isolation Forest configuration:

- Features:
  - `items`
  - `order_value_inr`
  - `distance_km`
  - `prep_time_min`
  - `rider_load`

- Contamination = 0.01
- Random seed = 42


## Anomaly Detection Results

| Method | Flagged Count | True Positives | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
|Z-score|120|120|1.000|1.000|1.000|
|IQR|157|120|0.764|1.000|0.866|
|Isolation Forest|120|118|0.983|0.983|0.983|

---

# 4. Isolation Forest Sensitivity Analysis

Different contamination values were tested to study the effect on anomaly detection performance.

| Contamination | Flagged Count | True Positives | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
|0.005|60|60|1.000|0.500|0.667|
|0.010|120|118|0.983|0.983|0.983|
|0.020|240|120|0.500|1.000|0.667|

## Deployment Recommendation

Isolation Forest with contamination 0.01 should be deployed because it provides the best balance between precision and recall in the sensitivity analysis, achieving 0.983 precision, 0.983 recall and 0.983 F1 score.

A z-score rule can fail when data has strong skew or when many extreme values influence the mean and standard deviation, causing masking effects. In this dataset, `order_value_inr` has a high skewness of **10.4733**, showing a highly skewed distribution. Although z-score performed well on this anomaly set, Isolation Forest is preferred because it considers multiple features and is more robust for complex abnormal behaviour.

---

# 5. Item-Based Collaborative Filtering

The interaction dataset was used to build an item-based restaurant recommendation system.

## Matrix Statistics

- Users: 2996
- Restaurants: 80

Matrix sparsity:

**0.917832**

The interaction matrix is approximately **91.78% sparse**.

The model used:

- 80/20 random train-test split
- random_state = 42
- User mean-centering
- Item-item cosine similarity
- Positive similarity neighbours only
- Maximum 10 neighbours


Predictions were generated using the weighted similarity approach:

- Only restaurants with positive similarity to the target restaurant were considered.
- The top 10 highest similarity neighbours were selected.
- The prediction used similarity-weighted centred ratings divided by the sum of absolute similarities.
- If no positive similarity neighbours existed, the user's mean rating was used.
- If the user had no training ratings, the global training mean was used.


## RMSE Comparison

| Model | RMSE |
|---|---:|
|Global Mean Predictor|1.1751|
|Item-based Collaborative Filtering|1.0055|

The item-based collaborative filtering model achieves lower RMSE than the global mean predictor because it uses restaurant similarity and individual user preferences instead of predicting the same average rating for every user.

---

# Top 5 Restaurant Recommendations

The recommendation lists exclude restaurants already rated by the respective users anywhere in `interactions.csv`.

## User 1

|Restaurant ID|Predicted Rating|
|---|---:|
|71|2.469076|
|58|2.343936|
|56|2.288605|
|46|2.282392|
|6|2.278685|

---

## User 2

|Restaurant ID|Predicted Rating|
|---|---:|
|42|4.781524|
|68|4.723649|
|10|4.698831|
|8|4.680101|
|59|4.644614|

---

## User 3

|Restaurant ID|Predicted Rating|
|---|---:|
|1|4.000000|
|11|4.000000|
|12|4.000000|
|13|4.000000|
|14|4.000000|

---

# Conclusion

The customer intelligence layer successfully identified behavioural customer segments, detected abnormal orders, and generated restaurant recommendations.

K-Means segmentation provided actionable customer groups, Isolation Forest provided robust anomaly detection, and item-based collaborative filtering improved rating prediction compared with the global baseline.