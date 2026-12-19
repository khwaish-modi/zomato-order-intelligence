# Hypothesis Testing Report

## 1. Weather Impact on Delivery Time


H0: Mean delivery time for clear and rain weather is equal.
H1: Mean delivery time for clear and rain weather is different.

Shapiro-Wilk Test:

Clear weather p-value: 0.00000
Rain weather p-value: 0.00001


Normality assumption failed.

Mann-Whitney U Test:

Statistic: 89128.50000
p-value: 0.00000
Significance Level: 0.05

Decision:

Reject H0. Weather has a statistically significant effect on delivery time.


## 2. City-wise Delivery Time Comparison


H0: Mean delivery time is equal across all cities.
H1: At least one city has a different mean delivery time.

One-way ANOVA:

Statistic: 0.66221
p-value: 0.61821
Significance Level: 0.05

Decision:

Fail to reject H0. No significant city-wise difference found.


## 3. Payment Mode and Cancellation


H0: Payment mode and cancellation are independent.
H1: Payment mode and cancellation are associated.

Observed Frequency Table:

cancelled        0    1
payment_mode           
card          1841   96
cod           1574  247
upi           4653  245
wallet         874   38


Expected Frequency Table:

cancelled               0           1
payment_mode                         
card          1810.269022  126.730978
cod           1701.858487  119.141513
upi           4577.541388  320.458612
wallet         852.331104   59.668896


Chi-square Statistic: 182.22491
p-value: 0.00000
Significance Level: 0.05

Decision:

Reject H0. Payment mode is associated with cancellation, but this does not prove causation.


## 4. Confidence Interval


95% Confidence Interval for Mean Delivery Time:

Lower Bound: 53.625
Upper Bound: 54.208

Interpretation:
The interval means we are 95% confident that the true population mean delivery time lies within this range.


Type I Error:
Rejecting H0 when it is actually true.

Type II Error:
Failing to reject H0 when H1 is actually true.
