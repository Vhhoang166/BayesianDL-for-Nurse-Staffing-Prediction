# Task 2 Conclusion (Benchmark)

- **Baseline single-facility:** We ran baseline models (SARIMA, XGBoost, LSTM) for one facility at a time, using only that facility’s 2024 history; test period Jan–Feb 2025. Accuracy is reported as wMAPE % (efficiency).
- **CNA (stable data):** For CNA hours, models achieve reasonable efficiency (e.g. XGBoost/LSTM mean wMAPE ~ 6.5–7.5%). Single-facility baselines are adequate for this target. Lower wMAPE % = better relative accuracy.
- **RN (stochastic / “nasty” data):** For RN hours, all three models show higher wMAPE (e.g. mean wMAPE ~ 34–25%). Relying only on one facility’s history is insufficient for RN.
- **Next step (Task 3):** We should use data from facilities in the same ownership (or similar group) to borrow signal and improve RN forecasts (Smart Borrowing / Data Augmentation).
