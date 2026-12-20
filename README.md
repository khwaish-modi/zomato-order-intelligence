# Zomato Order Intelligence

An end-to-end machine learning and MLOps system for predicting delivery time and cancellation risk using real-world order intelligence data.

The project covers:
- Data analysis and feature engineering
- ETA prediction
- Cancellation risk classification
- FastAPI model serving
- Monitoring and drift detection
- Fairness and responsible AI evaluation

## Project Overview

This project focuses on building a data-driven system to analyze Zomato orders, predict delivery time, identify cancellation patterns, and generate business insights using machine learning.

---

# Dataset Description

## orders.csv Data Dictionary

| Column | Description |
|---|---|
| order_id | Unique identifier for each order |
| customer_id | Unique identifier of customer |
| restaurant_id | Unique identifier of restaurant |
| city | City where the order was placed |
| order_value_inr | Order value in Indian Rupees |
| items | Number of items in the order |
| order_ts | Timestamp when order was placed |
| delivery_time_min | Delivery time in minutes |
| prep_time_min | Food preparation time in minutes |
| distance_km | Distance between restaurant and customer |
| rider_load | Number of active orders handled by rider |
| weather | Weather condition during delivery |
| payment_mode | Payment method used |
| cancelled | Whether order was cancelled (0/1) |

---

# Generated Files Description

| File | Description |
|---|---|
| data/orders.csv | Raw generated order dataset |
| data/orders_cleaned.csv | Cleaned order dataset after preprocessing |
| data/train.csv | Training dataset with missing values retained |
| data/test.csv | Testing dataset with missing values retained |
| data/train_imputed.csv | Training dataset after imputation |
| data/test_imputed.csv | Testing dataset after imputation |
| reports/ | Contains data audit, analysis and model reports |
| models/ | Contains trained machine learning models |

---

# Project Structure
zomato-order-intelligence/
│
├── app/              # FastAPI application and API endpoints
├── src/              # Feature engineering and ML utilities
├── models/           # Saved ML pipelines
├── mlops/            # Monitoring, drift detection and release gates
├── tests/            # API verification tests
├── data/             # Dataset files
├── docs/             # Model cards and decision records
├── reports/          # Project reports
├── scripts/          # Utility scripts
├── guardrails/       # Responsible AI guardrails
├── prompts/          # Support assistant prompts
├── Dockerfile        # Container deployment setup
├── requirements.txt  # Python dependencies
└── README.md         # Project documentation

## Future Improvements

- Real-time monitoring dashboard
- Automated model retraining pipeline
