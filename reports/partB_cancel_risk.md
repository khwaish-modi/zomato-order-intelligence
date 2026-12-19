\# Part B — Cancellation Risk Classification Model



\## 9. Problem Framing and Imbalance Diagnostics



The objective is to identify orders that have a high probability of cancellation before operational resources are committed.



\### Machine Learning Problem



\- Target variable: `cancelled`

\- Problem type: Supervised Binary Classification

\- Positive class: `cancelled = 1`

\- Output: Probability that an order will be cancelled



A cancellation is a rare event, therefore accuracy is not a suitable headline metric because a model predicting every order as completed can still achieve high accuracy.



Precision-Recall AUC is preferred because it focuses on identifying the minority cancellation class and captures the trade-off between correctly identifying cancellations and generating unnecessary alerts.



\### Class Distribution



Training set:



| Class | Count |

|-|-:|

|Not Cancelled (0)|2235|

|Cancelled (1)|157|



Training cancellation rate:



0.065426





Test set cancellation rate:



0.065635





\### Dummy Classifier



A classifier that always predicts "not cancelled" achieves:



Dummy Accuracy:



0.9343645



No-skill Precision-Recall AUC:



0.065635



The dummy accuracy is high because cancellations are rare, but this model completely fails to identify cancellation cases.



\---



\# 10. Leakage Audit



A leakage experiment was performed by intentionally including post-outcome variables:



\- `delivery\_time\_min`

\- `refund\_issued`



The leakage model achieved:



Leakage Model ROC-AUC:



0.997499





This confirms that these features contain information generated after the cancellation process and cannot be used for prediction at order time.



Therefore, they were removed from the final feature set.



Additional leakage exclusions:



| Column | Decision | Reason |

|-|-|-|

|order\_id|Excluded|Identifier only, no predictive meaning|

|cancelled|Excluded|Target variable|

|delivery\_time\_min|Excluded|Known only after delivery process|

|refund\_issued|Excluded|Created after cancellation handling|



Operational features:



|Feature|Decision|Reason|

|-|-|-|

|prep\_time\_min|Included|Available operationally before final cancellation risk decision|

|rider\_load|Included|Represents current operational workload and can be available during prediction|



\---



\# 11. Logistic Regression Models



\## Default Logistic Regression



Confusion Matrix:



\[\[2232    3]

\[ 147   10]]





Metrics:



|Metric|Value|

|-|-:|

|Precision|0.7692|

|Recall|0.0637|

|F1 Score|0.1176|



The model has high precision but very low recall, meaning it identifies only a small fraction of actual cancellations.



\---



\## Class Weighted Logistic Regression



Confusion Matrix:

\[\[2021 214]

\[  79  78]]





Metrics:



|Metric|Value|

|-|-:|

|Precision|0.2671|

|Recall|0.4968|

|F1 Score|0.3474|



Class weighting improves recall significantly by giving more importance to the minority cancellation class.



\---



\## Probability vs Prediction Example



|Actual|Probability|Prediction|

|-|-:|-:|

|0|0.021155|0|

|0|0.226165|0|

|0|0.012802|0|

|0|0.007489|0|

|1|0.452803|0|



The probability represents model confidence, while prediction depends on the classification threshold.



\---



\## Manual Metric Verification



Confusion matrix values:

TN = 2232

FP = 3

FN = 147

TP = 10





Manual calculation:



Precision:



0.7692307692



Recall:



0.0636942675



F1:



0.1176470588





The manually calculated values match the library implementation.



\---



\# 12. Cross Validation Comparison



Stratified 5-fold cross-validation was performed with shuffle=True and random\_state=42.



|Model|Precision|Recall|F1|PR-AUC|PR-AUC STD|ROC-AUC|

|-|-:|-:|-:|-:|-:|-:|

|Logistic Regression|0.4964|0.0495|0.0896|0.2576|0.0309|0.7755|

|Balanced Logistic|0.2270|0.4186|0.2942|0.2481|0.0281|0.7746|

|SMOTE Logistic|0.2734|0.3387|0.3023|0.2441|0.0273|0.7736|

|Random Forest|0.6575|0.0367|0.0694|0.2504|0.0346|0.7710|

|XGBoost|0.2201|0.3739|0.2761|0.2285|0.0291|0.7473|



The best model was selected using mean Precision-Recall AUC.



Selected Model:



\*\*Logistic Regression\*\*



Reason:



Logistic Regression achieved the highest mean PR-AUC value of 0.2576.



The difference between Logistic Regression and Random Forest was small compared with fold variation, but Logistic Regression was selected according to the defined selection criterion.



\---



\# 13. Decision Tree and Pruning



\## Unpruned Decision Tree



Train PR-AUC:



1.0000



Test PR-AUC:



0.0943





The unrestricted tree overfits the training data and performs poorly on unseen data.



\---



\## Pruned Decision Tree



Train PR-AUC:



0.2157



Test PR-AUC:



0.2228





The train-test gap reduced significantly after pruning, showing improved generalisation and reduced overfitting.



\---



\## Root Gini Impurity Verification



Manual Gini:



0.12229160957371832



Library Gini:



0.12229160957371843





Assertion Passed.



\---



\# 14. Threshold Tuning Using Business Cost



Business costs:



\- False Negative: INR 120

\- False Positive: INR 15



Threshold search range:



0.05 to 0.95 with step size 0.01





Best threshold:



0.12





Minimum validation cost:



5819.39 INR per 1000 orders





\## Test Performance at Selected Threshold



Confusion Matrix:

\[\[1991 244]

\[ 75  82]]





Metrics:



|Metric|Value|

|-|-:|

|Precision|0.2515|

|Recall|0.5223|

|Cost per 1000 orders|5292.64 INR|



The lower threshold increases recall, allowing more cancellation risks to be detected at the cost of more false alerts.



Saved threshold:



`models/cancel\_threshold.json`



\---



\# 15. SHAP Explanation



SHAP analysis was performed using the tree-based model.



\## Global Feature Importance



|Feature|Mean Absolute SHAP|

|-|-:|

|distance\_km|0.588|

|rider\_load|0.559|

|order\_value\_inr|0.537|

|payment\_mode\_cod|0.511|

|promo\_used|0.278|



These features contributed the most to cancellation risk predictions.



SHAP additivity was verified by confirming:



Base value + SHAP contributions = model raw output



for all three selected test orders.



Assertion Passed.



\---



\# 16. Final Pipeline Artefact



The final cancellation prediction pipeline was saved as:

models/cancel\_pipeline.joblib





File size:



0.1087 MB





SHA-256:

6569ec88d734b809efe72cd6ba0bbb625e88c677691b91923e583478f80858a2







The saved pipeline contains preprocessing and the trained model together, ensuring the same transformation path is used during inference.



Model files should never be loaded from untrusted sources because serialized objects can execute arbitrary code during loading.

