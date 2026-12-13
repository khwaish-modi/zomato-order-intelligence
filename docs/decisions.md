\# Model Decisions and Risk Register



\## Decision Records



| Date | Context | Decision | Consequence |

|---|---|---|---|

| 2026-12-01 | Training and serving pipelines may produce different features | Used the same `build\_features` function inside saved pipelines and API serving | Reduced training-serving skew risk and ensured consistent predictions |

| 2026-12-10 | Model deployment required reproducible environments | Created Dockerfile with pinned dependencies and Uvicorn service configuration | Enabled consistent deployment across different environments |

| 2026-12-15 | Monitoring was required after model release | Implemented structured JSON logging and latency metrics without storing user data | Enabled model monitoring while protecting privacy |

| 2026-12-18 | Cancellation prediction affects customer-related actions | Added fairness evaluation across cities and human oversight policy | Reduced risk of unfair automated decisions |



\---



\# Risk Register



| Risk | Impact | Likelihood | Mitigation |

|---|---|---|---|

| Data drift | Model performance may decrease when real-world patterns change | Medium | Monitor PSI and KS statistics regularly |

| Training-serving skew | API predictions may differ from offline evaluation | Low | Shared `build\_features` function inside saved pipelines |

| False cancellation alerts | Customers may receive unnecessary interventions | Medium | Use human review and confidence-based actions |

| Fairness differences across cities | Some groups may experience different prediction quality | Medium | Track fairness metrics and adjust thresholds if required |

| Privacy leakage through logs | Sensitive information may be exposed | Low | Store only monitoring information without identifiers |

| Model over-reliance | Automated predictions may replace human judgement | Medium | Maintain human oversight policy |

## Additional Documentation Note

Maintaining clear documentation improves reproducibility and helps future engineers understand project decisions.

