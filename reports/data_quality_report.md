# Data Quality Report

## Dataset
Orders Dataset

## Initial Data

- Raw dataset rows: 12,400
- Columns: 16

## Issues Found

### Missing Values
Handled missing values in:
- distance_km
- prep_time_min
- rider_load
- weather

### Duplicate Records

- Duplicate order rows found: 400
- Duplicate rows removed: 400

### Invalid Values

Fixed:
- Negative distance values
- Zero item orders

### City Standardization

Before cleaning:
- Multiple formats of city names:
  - Pune
  - PUNE
  - pune
  - Pune with spaces

After cleaning:

Standardized cities:
- Pune
- Mumbai
- Bengaluru
- Hyderabad
- Delhi

## Final Dataset

- Final rows: 12,000
- Missing values: 0
- Duplicate rows: 0
- Invalid values: 0

## Status

Data preparation completed successfully and dataset is ready for machine learning models.