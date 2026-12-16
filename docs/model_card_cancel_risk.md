\# Model Card: Cancel Risk Prediction Model



\## Model Overview



\*\*Model Name:\*\* Zomato Order Cancellation Risk Model  

\*\*Version:\*\* 1.0  

\*\*Task:\*\* Binary Classification  

\*\*Purpose:\*\* Predict probability that an order may be cancelled.



\---



\## Intended Use



The model is intended to identify potentially risky orders early so that operational teams can take preventive actions.



Possible uses:

\- Proactive customer communication

\- Delivery issue prevention

\- Support prioritization



The model output should support human decisions and should not automatically penalize customers or delivery partners.



\---



\## Training Data



The model was trained using generated Zomato order data.



Input features include:

\- restaurant\_id

\- customer\_id

\- order\_ts

\- city

\- items

\- order\_value\_inr

\- distance\_km

\- prep\_time\_min

\- rider\_load

\- weather

\- payment\_mode

\- promo\_used



The saved pipeline includes:

\- Feature engineering using `build\_features`

\- Preprocessing

\- Classification model



\---



\## Model Performance



Evaluation includes:



| Metric | Requirement |

|---|---|

| Precision-Recall AUC | Compared against positive class rate |

| Probability validity | No NaN probabilities |

| Output validity | Labels restricted to 0 and 1 |



\---



\## Segment Performance



Performance should be reviewed across:

\- Cities

\- Weather conditions

\- Customer groups



Fairness evaluation was performed using city-level metrics.



\---



\## Limitations



\- Cancellation behavior may change over time.

\- Rare cancellation events can make evaluation metrics unstable.

\- Model predictions represent risk probability, not certainty.



\---



\## Ethical Considerations



The model should only be used for assistance and prioritization.



Human review should be maintained for high-risk cases.



Potential risks:

\- False positives causing unnecessary interventions

\- Differences in performance between cities

\- Over-reliance on automated decisions



Mitigation:

\- Monitor fairness metrics

\- Review drift regularly

\- Keep human oversight for important actions



\## Maintenance Note



The cancellation risk model requires continuous monitoring for fairness, drift and prediction reliability after deployment.

