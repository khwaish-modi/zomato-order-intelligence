# Part A — Data Cleaning Audit Report

## Dataset Cleaning Summary

The raw orders dataset was cleaned using the following steps:

1. Removed exact duplicate rows.
2. Standardized string values and handled missing weather values.
3. Corrected data types including order value conversion and timestamp parsing.
4. Removed impossible values such as zero items and negative distances.

## Cleaning Step Log

| Stage | Cleaning Action | Rows Remaining | Missing Cells (distance_km, prep_time_min, rider_load, weather) |
|---|---|---|---|
| Raw Dataset | Original orders.csv | 12400 | 1245 |
| Step 1 | Removed duplicate rows | 12000 | 1200 |
| Step 2 | Standardized strings and converted NA weather values to missing | 12000 | 1440 |
| Step 3 | Corrected data types and parsed timestamps | 12000 | 1440 |
| Step 4 | Removed impossible values (zero items and negative distance) | 11960 | 1437 |

## Duplicate Removal

Duplicate rows removed:

- 400 duplicate orders

## Data Standardization

Applied transformations:

- Removed extra whitespace from string columns
- Converted city names to title case
- Replaced Bangalore with Bengaluru
- Converted text "NA" in weather column into missing values

Final city values:

- Bengaluru
- Mumbai
- Delhi
- Hyderabad
- Pune

## Type Corrections

Applied:

- Converted order_value_inr from text format (example: INR 1,240) to numeric float
- Parsed order timestamps using the two supported date formats:
  - `%Y-%m-%d %H:%M`
  - `%d/%m/%Y %H:%M`

## Invalid Value Removal

Removed:

- Orders with items = 0
- Orders with negative distance_km

Final cleaned dataset size:

**11960 rows**

## Train/Test Split

The cleaned dataset was split using:

- Train size: 80%
- Test size: 20%
- Random seed: 42
- Stratification column: cancelled

Generated files:

- data/train.csv
- data/test.csv

## Outlier Detection

Outliers were detected using the Interquartile Range (IQR) method.

The IQR fences were calculated only from the training dataset and applied to both train and test datasets.

Outlier counts:

| Dataset | Outliers |
|---|---|
| Train | 124 |
| Test | 30 |

## Imputation

Missing values were filled using training data statistics only.

Methods:

- Numerical columns → Training median
- Weather column → Training mode

Generated files:

- data/train_imputed.csv
- data/test_imputed.csv

Final missing values:

- Train: 0
- Test: 0