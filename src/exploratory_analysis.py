import pandas as pd
import numpy as np


train = pd.read_csv("data/train_imputed.csv")


print("Dataset Shape:")
print(train.shape)


# -----------------------------
# 1. Skewness Analysis
# -----------------------------

print("\n----- Skewness Analysis -----")

features = ["delivery_time_min", "order_value_inr"]

for col in features:
    before = train[col].skew()

    log_value = np.log1p(train[col])
    after = log_value.skew()

    print(f"\n{col}")
    print("Before log:", before)
    print("After log:", after)

# Save skewness report as markdown

skewness_table = pd.DataFrame({
    "Feature": [
        "delivery_time_min",
        "order_value_inr"
    ],
    "Before Log Transform": [
        train["delivery_time_min"].skew(),
        train["order_value_inr"].skew()
    ],
    "After Log Transform": [
        np.log1p(train["delivery_time_min"]).skew(),
        np.log1p(train["order_value_inr"]).skew()
    ]
})


with open("reports/exploratory_analysis.md", "w") as f:
    f.write("# Exploratory Analysis Report\n\n")
    f.write("## Skewness Analysis\n\n")
    f.write(
        skewness_table.to_markdown(index=False)
    )

# -----------------------------
# 2. Correlation Analysis
# -----------------------------

print("\n----- Top Correlations -----")

numeric = train.select_dtypes(include=np.number)

correlation = (
    numeric
    .corr()["delivery_time_min"]
    .drop("delivery_time_min")
    .abs()
    .sort_values(ascending=False)
)


print(correlation.head(3))


correlation.head(3).to_csv(
    "reports/top_correlations.csv"
)


# -----------------------------
# 3. Data Quality Report
# -----------------------------

quality = pd.DataFrame({
    "Dimension": [
        "Accuracy",
        "Completeness",
        "Consistency",
        "Timeliness"
    ],

    "Defect Found": [
        "Zero item orders and negative distance values",
        "Missing values and NA text in weather",
        "Different city spellings, date formats and INR text values",
        "No timestamps outside required range"
    ],

    "Affected Rows": [
        40,
        240,
        "Multiple formatting issues",
        0
    ],

    "Cleaning Step": [
        "Cleaning step 4",
        "Cleaning step 2",
        "Cleaning step 2 and 3",
        "No correction required"
    ]
})


quality.to_markdown(
    "reports/data_quality_report.md",
    index=False
)


print("\nEDA completed!")