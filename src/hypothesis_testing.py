import pandas as pd
import numpy as np

from scipy.stats import (
    shapiro,
    ttest_ind,
    mannwhitneyu,
    f_oneway,
    kruskal,
    chi2_contingency
)


train = pd.read_csv("data/train_imputed.csv")

report = []


# ------------------------------------------------
# 1. Weather: Clear vs Rain
# ------------------------------------------------

clear = train[train["weather"] == "clear"]["delivery_time_min"].sample(
    500,
    random_state=42
)

rain = train[train["weather"] == "rain"]["delivery_time_min"].sample(
    500,
    random_state=42
)


clear_normality = shapiro(clear)
rain_normality = shapiro(rain)


report.append("# Hypothesis Testing Report\n")


report.append("## 1. Weather Impact on Delivery Time\n")

report.append(
f"""
H0: Mean delivery time for clear and rain weather is equal.
H1: Mean delivery time for clear and rain weather is different.

Shapiro-Wilk Test:

Clear weather p-value: {clear_normality.pvalue:.5f}
Rain weather p-value: {rain_normality.pvalue:.5f}
"""
)


if clear_normality.pvalue > 0.05 and rain_normality.pvalue > 0.05:

    test = ttest_ind(clear, rain)

    report.append(
f"""
Both groups are normally distributed.

Independent Two Sample T-Test:

Statistic: {test.statistic:.5f}
p-value: {test.pvalue:.5f}
Significance Level: 0.05

Decision:
"""
    )

else:

    test = mannwhitneyu(clear, rain)

    report.append(
f"""
Normality assumption failed.

Mann-Whitney U Test:

Statistic: {test.statistic:.5f}
p-value: {test.pvalue:.5f}
Significance Level: 0.05

Decision:
"""
    )


if test.pvalue < 0.05:
    report.append(
        "Reject H0. Weather has a statistically significant effect on delivery time.\n"
    )
else:
    report.append(
        "Fail to reject H0. No statistically significant difference found.\n"
    )


# ------------------------------------------------
# 2. City comparison
# ------------------------------------------------

report.append("\n## 2. City-wise Delivery Time Comparison\n")


city_groups = [
    group["delivery_time_min"].values
    for _, group in train.groupby("city")
]


anova = f_oneway(*city_groups)


report.append(
f"""
H0: Mean delivery time is equal across all cities.
H1: At least one city has a different mean delivery time.

One-way ANOVA:

Statistic: {anova.statistic:.5f}
p-value: {anova.pvalue:.5f}
Significance Level: 0.05

Decision:
"""
)


if anova.pvalue < 0.05:
    report.append(
        "Reject H0. Delivery time differs significantly between cities.\n"
    )
else:
    report.append(
        "Fail to reject H0. No significant city-wise difference found.\n"
    )


# ------------------------------------------------
# 3. Payment mode vs Cancellation
# ------------------------------------------------

report.append("\n## 3. Payment Mode and Cancellation\n")


table = pd.crosstab(
    train["payment_mode"],
    train["cancelled"]
)


chi2, p, dof, expected = chi2_contingency(table)


report.append(
f"""
H0: Payment mode and cancellation are independent.
H1: Payment mode and cancellation are associated.

Observed Frequency Table:

{table.to_string()}


Expected Frequency Table:

{pd.DataFrame(expected,
index=table.index,
columns=table.columns).to_string()}


Chi-square Statistic: {chi2:.5f}
p-value: {p:.5f}
Significance Level: 0.05

Decision:
"""
)


if p < 0.05:
    report.append(
        "Reject H0. Payment mode is associated with cancellation, but this does not prove causation.\n"
    )
else:
    report.append(
        "Fail to reject H0. No significant association found.\n"
    )


# ------------------------------------------------
# 4. Confidence Interval
# ------------------------------------------------


report.append("\n## 4. Confidence Interval\n")


mean = train["delivery_time_min"].mean()
std = train["delivery_time_min"].std()
n = len(train)


margin = 1.96 * std / np.sqrt(n)


lower = mean - margin
upper = mean + margin


report.append(
f"""
95% Confidence Interval for Mean Delivery Time:

Lower Bound: {lower:.3f}
Upper Bound: {upper:.3f}

Interpretation:
The interval means we are 95% confident that the true population mean delivery time lies within this range.


Type I Error:
Rejecting H0 when it is actually true.

Type II Error:
Failing to reject H0 when H1 is actually true.
"""
)


with open(
    "reports/hypothesis_test_report.md",
    "w"
) as f:
    f.write("\n".join(report))


print("Hypothesis testing completed!")