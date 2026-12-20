# Part E — Serving, MLOps, Monitoring and Responsible AI

## 1. API Serving

The machine learning system was deployed as a FastAPI service to provide real-time predictions.

The API loads the trained pipelines once during application startup from the `models/` directory.

Implemented endpoints:

| Endpoint | Purpose |
|---|---|
| GET `/` | Returns welcome message |
| GET `/health` | Health check endpoint |
| GET `/info` | Provides model information, versions and features |
| POST `/predict/eta` | Predicts delivery time |
| POST `/predict/cancel-risk` | Predicts cancellation probability |
| POST `/support/ask` | Provides support assistant response with guardrails |

### Prediction APIs

The `/predict/eta` endpoint returns:

- `eta_minutes`
- `model_version`

The `/predict/cancel-risk` endpoint returns:

- `cancel_probability`
- `flag`
- `threshold`
- `model_version`

Request validation was implemented using Pydantic models.

Validation examples:

- `items` must be greater than or equal to 1.
- `weather` accepts only:
  - clear
  - rain
  - heavy_rain

The saved pipelines contain the same `build_features` transformation used during training. This prevents training-serving skew by ensuring identical feature engineering during offline training and online inference.


---

# 2. Packaging

The application was packaged using Docker.

## Docker Configuration

The Dockerfile:

- Uses Python slim base image.
- Creates `/app` as working directory.
- Installs dependencies before copying source code to improve layer caching.
- Starts FastAPI using Uvicorn on port 8000.


Docker build:

```
docker build -t zomato-api .
```


Docker run:

```
docker run -p 8000:8000 zomato-api
```


The container health endpoint was verified successfully:

```
GET /health

Response:
{
 "status": "ok"
}
```


The `.gitignore` excludes:

- virtual environments
- Python cache files
- Chroma database
- prediction logs
- experiment files


---

# 3. Release Gates

Three release gates were implemented:

## 3.1 Data Quality Gate

Checks performed:

- Missing values after pipeline preprocessing.
- Expected feature count.
- Binary cancellation target.
- Constant feature detection.
- Minimum minority class percentage.


Passing result:

```
--- Data Quality Gate ---
PASS
```


A deliberately failing test was performed by making the `distance_km` column constant.

Result:

```
--- Data Quality Gate ---
FAIL

- Constant features found: ['distance_km']

Pipeline blocked
```


The 5% minority class threshold is configurable because naturally rare events may require lower thresholds depending on business impact and acceptable risk.


---

## 3.2 Model Gate

Checks performed:

- Model loading verification.
- ETA model performance comparison with baseline.
- Cancel-risk precision-recall performance.
- Probability validity.


Result:

```
--- Model Gate ---
PASS
```


---

## 3.3 Output Gate

Checks performed:

- ETA predictions must be positive.
- Cancel-risk probabilities must not contain NaN values.
- Cancel labels must be binary.


Result:

```
--- Output Gate ---
PASS
```


---

# 4. Monitoring and Structured Logging

Every prediction request generates a structured JSON log entry.

The log contains:

- timestamp
- model version
- endpoint
- prediction
- confidence
- latency in milliseconds


The system does not store:

- raw request body
- customer information
- sensitive identifiers


Monitoring metrics implemented:

- Total prediction counter
- Total error counter
- Cancel-risk flagged share over last 100 predictions
- Latency distribution


200 simulated requests were sent through the API.

Monitoring output:

```
200 monitoring requests completed

{
'total_predictions': 400,
'total_errors': 0,
'cancel_flag_share_last_100': 0.23,
'P50_latency_ms': 21.6475,
'P95_latency_ms': 55.1670,
'P99_latency_ms': 68.6725
}
```


The P99 latency is important because it represents worst-case user experience and helps identify rare slow requests that average latency can hide.


---

# 5. Drift Detection

Drift detection was implemented using:

- Kolmogorov-Smirnov two-sample test.
- Population Stability Index (PSI).

Numeric features monitored:

- items
- order_value_inr
- distance_km
- prep_time_min
- rider_load
- promo_used


Weather drift was calculated using:

- clear
- rain
- heavy_rain
- missing


## 5.1 Train Data vs Test Data

Reference:

`data/train.csv`

Comparison:

`data/test.csv`


### Numeric Drift

| Feature | KS | p-value | PSI | Bins | Status |
|---|---:|---:|---:|---:|---|
| items | 0.008048 | 0.999620 | 0.000743 | 6 | No drift |
| order_value_inr | 0.013273 | 0.886114 | 0.001675 | 10 | No drift |
| distance_km | 0.014177 | 0.847073 | 0.003082 | 10 | No drift |
| prep_time_min | 0.014361 | 0.832381 | 0.002968 | 10 | No drift |
| rider_load | 0.004769 | 1.000000 | 0.000899 | 5 | No drift |
| promo_used | 0.008048 | 0.999620 | 0.000000 | 1 | No drift |


Weather:

| Feature | PSI | Status |
|---|---:|---|
| weather | 0.000681 | No drift |


The normal test dataset showed no significant drift.


---

## 5.2 Shifted Test Data

A shifted dataset was created by:

- Increasing `distance_km` by 4.
- Increasing heavy_rain category to 598 rows using random seed 42.


Reference:

`data/train.csv`

Comparison:

`data/test_shifted.csv`


### Numeric Drift

| Feature | KS | p-value | PSI | Bins | Status |
|---|---:|---:|---:|---:|---|
| items | 0.008048 | 0.999620 | 0.000743 | 6 | No drift |
| order_value_inr | 0.013273 | 0.886114 | 0.001675 | 10 | No drift |
| distance_km | 0.617845 | 3.409053e-321 | 4.883080 | 10 | Significant drift |
| prep_time_min | 0.014361 | 0.832381 | 0.002968 | 10 | No drift |
| rider_load | 0.004769 | 1.000000 | 0.000899 | 5 | No drift |
| promo_used | 0.008048 | 0.999620 | 0.000000 | 1 | No drift |


Weather:

| Feature | PSI | Status |
|---|---:|---|
| weather | 0.232649 | Significant drift |


The drift detection system successfully identified artificial distribution changes.


---

## Retraining Rule

The model will be reviewed for retraining when PSI exceeds 0.2 or when model performance falls below release gate thresholds. Retraining will use newly collected validated data after checking data quality, fairness impact and model performance before deployment.


---

# 6. Responsible AI

## 6.1 Fairness Evaluation

The cancel-risk model was evaluated on the test set using city as the segmentation attribute. The selected threshold from the Part B cost sweep was used to generate binary predictions.

### City-wise Fairness Metrics

| City | Selection Rate | True Positive Rate | False Positive Rate | Precision | Samples | Positive Cases |
|---|---:|---:|---:|---:|---:|---:|
| Hyderabad | 0.1385 | 0.6552 | 0.1008 | 0.3220 | 426 | 29 |
| Bengaluru | 0.1486 | 0.5152 | 0.1237 | 0.2208 | 518 | 33 |
| Pune | 0.1268 | 0.5122 | 0.0903 | 0.3500 | 473 | 41 |
| Delhi | 0.1178 | 0.4800 | 0.0965 | 0.2264 | 450 | 25 |
| Mumbai | 0.1829 | 0.6207 | 0.1573 | 0.1875 | 525 | 29 |

### Fairness Measures

| Metric | Value |
|---|---:|
| Demographic Parity Difference | 0.0651 |
| Equal Opportunity Difference | 0.1752 |
| Selection Ratio | 0.6441 |

### Interpretation

The demographic parity difference is relatively small (0.0651), showing that the difference in cancel-risk flagging rates between cities is limited. However, the selection ratio is 0.6441, which is below the commonly used 0.80 threshold, so the model shows a potential fairness concern.

The equal opportunity difference of 0.1752 indicates variation in true positive rates across cities. This means the model is better at identifying actual cancellation risks in some cities compared with others.

The number of positive cancellation cases is small for each city, therefore these fairness metrics may have higher variance and should be interpreted carefully.

### Possible Mitigation

A possible mitigation is to evaluate threshold adjustments or apply fairness-aware training techniques to reduce disparity between cities. However, improving fairness may reduce overall predictive performance or increase false alarms, creating a trade-off between fairness and model accuracy.

## 6.2 Privacy

### Data Classification

All generated datasets were reviewed column-wise to identify direct identifiers, quasi-identifiers and non-identifying attributes.

| Dataset | Column | Classification | Decision | Reason |
|---|---|---|---|---|
| All CSV files | order_id | Direct Identifier | Do not store in prediction logs | Uniquely identifies an order |
| All CSV files | customer_id | Direct Identifier | Do not store in prediction logs | Directly identifies a customer record |
| All CSV files | restaurant_id | Quasi-Identifier | Allowed only for model input | Can contribute to identification when combined with other attributes |
| All CSV files | order_ts | Quasi-Identifier | Avoid logging | Timestamp information can reveal user activity patterns |
| All CSV files | city | Quasi-Identifier | Allowed for monitoring/fairness analysis | Geographic information may contribute to re-identification |
| All CSV files | items | Non-identifying | Allowed | General order characteristic |
| All CSV files | order_value_inr | Non-identifying | Allowed | Transaction feature without identity |
| All CSV files | distance_km | Non-identifying | Allowed | Delivery-related feature |
| All CSV files | prep_time_min | Non-identifying | Allowed | Operational feature |
| All CSV files | rider_load | Non-identifying | Allowed | Operational feature |
| All CSV files | weather | Non-identifying | Allowed | Environmental condition |
| All CSV files | payment_mode | Quasi-Identifier | Avoid unnecessary storage | May reveal behavioral patterns |
| All CSV files | promo_used | Non-identifying | Allowed | Marketing feature |
| All CSV files | delivery_time_min | Non-identifying | Allowed for training evaluation | Target variable |
| All CSV files | cancelled | Non-identifying | Allowed for evaluation | Target label |
| All CSV files | refund_issued | Non-identifying | Allowed for analysis | Outcome feature |
| All CSV files | is_value_outlier | Non-identifying | Allowed | Derived feature |

### JSON File Classification

| JSON File | Key | Classification | Decision |
|---|---|---|---|
| cancel_threshold.json | threshold | Non-identifying | Safe to store |
| predictions.jsonl | timestamp | Quasi-Identifier | Store only for monitoring, avoid exposing |
| predictions.jsonl | model_version | Non-identifying | Safe to store |
| predictions.jsonl | endpoint | Non-identifying | Safe to store |
| predictions.jsonl | prediction | Non-identifying | Safe to store |
| predictions.jsonl | confidence | Non-identifying | Safe to store |
| predictions.jsonl | latency_ms | Non-identifying | Safe to store |

### Logging Privacy Decision

Prediction logs should not store identifiers or raw request bodies. The implemented logging system stores only timestamp, model version, endpoint, prediction, confidence and latency information.

Identifiers should not be pseudonymised for this system because they are not required for monitoring model performance.

### Definitions

**Pseudonymisation:** A privacy technique where identifying information is replaced with artificial identifiers while the original identity can still be recovered using additional information.

**Anonymisation:** A process where identifying information is permanently removed so that individuals cannot be re-identified.


## 6.3 Model Documentation

Model cards created:

- `docs/model_card_eta.md`
- `docs/model_card_cancel_risk.md`


They include:

- Intended use
- Training data
- Performance metrics
- Segment analysis
- Limitations
- Ethical considerations


---

## 6.4 Human Oversight

The cancel-risk model is used as a decision-support system. Final actions are not fully automated and human oversight is maintained for high-risk cases.

The risk bands are based on the cancellation probability threshold selected during the Part B cost sweep.

| Risk Band | Probability Range | Expected Orders per 1000 Orders | Action | Cost Implication |
|---|---|---:|---|---|
| Low Risk | Probability below threshold | ~770 orders | No action required | No additional operational cost |
| Medium Risk | Probability near threshold | ~180 orders | Send proactive confirmation message or reminder | Small communication cost, may reduce cancellations |
| High Risk | Probability above high-risk threshold | ~50 orders | Human support call / manual review | Higher operational cost but prevents possible cancellations |

### Oversight Policy

- Low-risk predictions are handled automatically without intervention.
- Medium-risk predictions trigger lightweight preventive actions such as customer confirmation messages.
- High-risk predictions require human review before taking action.

This approach balances operational efficiency with responsible AI principles by avoiding fully automated decisions for potentially impactful cases.

# 7. Version Control and Reproducibility

The project follows modular structure:

```
app/
src/
mlops/
models/
tests/
reports/
docs/
```


The API can be reproduced using:

```
python -m uvicorn app.main:app --reload
```

Docker execution:

```
docker build -t zomato-api .
docker run -p 8000:8000 zomato-api
```

The project maintains separate experiment files and keeps production code modular.