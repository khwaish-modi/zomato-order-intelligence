\# Model Card: ETA Prediction Model



\## Model Overview



\*\*Model Name:\*\* Zomato Order Delivery Time Prediction Model  

\*\*Version:\*\* 1.0  

\*\*Task:\*\* Regression  

\*\*Purpose:\*\* Predict expected delivery time in minutes for food orders.



\---



\## Intended Use



The model is intended to assist operational decision-making by estimating delivery time based on order and delivery-related features.



Possible uses:

\- Delivery time estimation

\- Customer experience improvement

\- Operational planning



The model should not be used as a strict guarantee of delivery time.



\---



\## Training Data



The model was trained using generated Zomato order data containing order details, restaurant information, delivery conditions and operational features.



Important input features include:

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



Feature engineering is shared between training and serving using the same `build\_features` function to prevent training-serving skew.



\---



\## Model Performance



Evaluation metrics:



| Metric | Value |

|---|---|

| RMSE | Evaluated during model gate |

| Feature Count | 31 transformed features |



The model gate verifies that ETA performance remains better than the baseline model.



\---



\## Segment Performance



Performance should be monitored across:

\- Cities

\- Weather conditions

\- Order sizes

\- Distance ranges



No guarantee is made that performance is identical across all segments.



\---



\## Limitations



\- The model depends on the quality and representativeness of historical data.

\- Unexpected conditions such as extreme weather or operational disruptions may reduce accuracy.

\- Predictions are estimates and not guaranteed delivery times.



\---



\## Ethical Considerations



The model should support delivery operations and should not negatively impact customers or delivery partners.



Regular monitoring is required to detect:

\- Data drift

\- Performance degradation

\- Unexpected prediction behavior



\## Maintenance Note



The ETA model should be monitored periodically for performance degradation and data distribution changes.

