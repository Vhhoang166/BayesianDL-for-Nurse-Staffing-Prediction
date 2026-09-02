# CNA Staffing Hours Forecast – Benchmark (Task 2)

Train: All 2024. Test: Jan 2025, Feb 2025. Target: **Hrs_CNA**. Features: lags 1, 2, 7; DayOfWeek; IsWeekend; Month.

---

## Pivot view (wMAPE % by facility)

- **105005** CORAL GABLES NURSING.. — SARIMA Jan 7.72% Feb 9.56%; XGBoost Jan 13.45% Feb 8.97%; LSTM Jan 8.45% Feb 5.92%
- **105924** BLOUNTSTOWN HEALTH A.. — SARIMA Jan 6.77% Feb 16.74%; XGBoost Jan 6.93% Feb 12.78%; LSTM Jan 8.84% Feb 12.22%
- **105930** VILLA HEALTHCARE & R.. — SARIMA Jan 3.61% Feb 4.14%; XGBoost Jan 5.17% Feb 4.8%; LSTM Jan 2.73% Feb 2.48%
- **105937** BLUE PALMS HEALTH AN.. — SARIMA Jan 4.09% Feb 5.61%; XGBoost Jan 4.71% Feb 4.44%; LSTM Jan 5.15% Feb 8.46%
- **105002** BEACH STREET HEALTH .. — SARIMA Jan 4.54% Feb 4.59%; XGBoost Jan 4.69% Feb 3.01%; LSTM Jan 5.09% Feb 5.77%
- **105769** SOLARIS HEALTHCARE L.. — SARIMA Jan 4.37% Feb 5.28%; XGBoost Jan 5.4% Feb 6.76%; LSTM Jan 4.98% Feb 6.78%
- **105786** NURSING & REHABILITA.. — SARIMA Jan 6.09% Feb 4.37%; XGBoost Jan 7.49% Feb 5.16%; LSTM Jan 4.62% Feb 2.88%
- **105792** LIFE CARE CENTER OF .. — SARIMA Jan 5.14% Feb 6.3%; XGBoost Jan 5.44% Feb 3.78%; LSTM Jan 10.6% Feb 58.86%
- **105009** GOLFCREST NURSING CE.. — SARIMA Jan 10.73% Feb 4.5%; XGBoost Jan 12.02% Feb 4.53%; LSTM Jan 10.12% Feb 4.41%
- **105840** EMORY L BENNETT MEMO.. — SARIMA Jan 9.19% Feb 8.48%; XGBoost Jan 5.92% Feb 4.83%; LSTM Jan 6.78% Feb 4.41%
- **105804** VIVO HEALTHCARE FORT.. — SARIMA Jan 4.52% Feb 7.12%; XGBoost Jan 10.46% Feb 7.3%; LSTM Jan 4.19% Feb 5.47%
- **105803** TERRACE OF HIALEAH, .. — SARIMA Jan 7.75% Feb 12.43%; XGBoost Jan 4.09% Feb 4.23%; LSTM Jan 6.67% Feb 8.04%
- **105001** BEDROCK REHABILITATI.. — SARIMA Jan 1.9% Feb 1.38%; XGBoost Jan 5.63% Feb 6.05%; LSTM Jan 2.88% Feb 2.72%
- **105762** PROSPER HEALTH AND R.. — SARIMA Jan 3.35% Feb 2.09%; XGBoost Jan 9.55% Feb 9.65%; LSTM Jan 4.67% Feb 7.53%
- **105712** ALHAMBRA HEALTHCARE .. — SARIMA Jan 14.91% Feb 25.13%; XGBoost Jan 10.15% Feb 3.47%; LSTM Jan 9.75% Feb 4.03%
- **105718** ASPIRE AT CENTRAL PA.. — SARIMA Jan 4.18% Feb 3.42%; XGBoost Jan 3.1% Feb 3.84%; LSTM Jan 3.03% Feb 2.8%

---

## Full metrics (wMAPE %, RMSE, MAE by model)

**105005 CORAL GABLES NURSING..**
- SARIMA: wMAPE Jan 7.72% Feb 9.56%; RMSE Jan 20.47 Feb 27.76; MAE Jan 18.15 Feb 22.28
- XGBoost: wMAPE Jan 13.45% Feb 8.97%; RMSE Jan 34.48 Feb 22.86; MAE Jan 31.62 Feb 20.91
- LSTM: wMAPE Jan 8.45% Feb 5.92%; RMSE Jan 22.09 Feb 15.77; MAE Jan 19.87 Feb 13.8

**105924 BLOUNTSTOWN HEALTH A..**
- SARIMA: wMAPE Jan 6.77% Feb 16.74%; RMSE Jan 22.23 Feb 55.97; MAE Jan 16.82 Feb 48.41
- XGBoost: wMAPE Jan 6.93% Feb 12.78%; RMSE Jan 23.22 Feb 42.44; MAE Jan 17.21 Feb 36.96
- LSTM: wMAPE Jan 8.84% Feb 12.22%; RMSE Jan 32.33 Feb 39.29; MAE Jan 21.96 Feb 35.33

**105930 VILLA HEALTHCARE & R..**
- SARIMA: wMAPE Jan 3.61% Feb 4.14%; RMSE Jan 11.0 Feb 12.26; MAE Jan 8.68 Feb 10.0
- XGBoost: wMAPE Jan 5.17% Feb 4.8%; RMSE Jan 14.58 Feb 14.28; MAE Jan 12.44 Feb 11.6
- LSTM: wMAPE Jan 2.73% Feb 2.48%; RMSE Jan 8.91 Feb 7.94; MAE Jan 6.57 Feb 5.99

**105937 BLUE PALMS HEALTH AN..**
- SARIMA: wMAPE Jan 4.09% Feb 5.61%; RMSE Jan 6.02 Feb 9.22; MAE Jan 4.95 Feb 6.97
- XGBoost: wMAPE Jan 4.71% Feb 4.44%; RMSE Jan 6.95 Feb 6.41; MAE Jan 5.71 Feb 5.52
- LSTM: wMAPE Jan 5.15% Feb 8.46%; RMSE Jan 7.53 Feb 12.16; MAE Jan 6.24 Feb 10.51

**105002 BEACH STREET HEALTH ..**
- SARIMA: wMAPE Jan 4.54% Feb 4.59%; RMSE Jan 11.29 Feb 10.46; MAE Jan 8.86 Feb 8.73
- XGBoost: wMAPE Jan 4.69% Feb 3.01%; RMSE Jan 12.33 Feb 6.88; MAE Jan 9.15 Feb 5.73
- LSTM: wMAPE Jan 5.09% Feb 5.77%; RMSE Jan 12.14 Feb 12.94; MAE Jan 9.93 Feb 10.99

**105769 SOLARIS HEALTHCARE L..**
- SARIMA: wMAPE Jan 4.37% Feb 5.28%; RMSE Jan 13.94 Feb 17.36; MAE Jan 11.63 Feb 14.39
- XGBoost: wMAPE Jan 5.4% Feb 6.76%; RMSE Jan 17.64 Feb 21.24; MAE Jan 14.4 Feb 18.43
- LSTM: wMAPE Jan 4.98% Feb 6.78%; RMSE Jan 16.3 Feb 21.44; MAE Jan 13.26 Feb 18.46

**105786 NURSING & REHABILITA..**
- SARIMA: wMAPE Jan 6.09% Feb 4.37%; RMSE Jan 18.57 Feb 13.1; MAE Jan 15.31 Feb 10.64
- XGBoost: wMAPE Jan 7.49% Feb 5.16%; RMSE Jan 21.88 Feb 13.95; MAE Jan 18.82 Feb 12.56
- LSTM: wMAPE Jan 4.62% Feb 2.88%; RMSE Jan 15.82 Feb 10.05; MAE Jan 11.61 Feb 7.0

**105792 LIFE CARE CENTER OF ..**
- SARIMA: wMAPE Jan 5.14% Feb 6.3%; RMSE Jan 21.72 Feb 26.73; MAE Jan 18.69 Feb 23.24
- XGBoost: wMAPE Jan 5.44% Feb 3.78%; RMSE Jan 24.21 Feb 17.63; MAE Jan 19.78 Feb 13.95
- LSTM: wMAPE Jan 10.6% Feb 58.86%; RMSE Jan 46.28 Feb 236.66; MAE Jan 38.55 Feb 217.29

**105009 GOLFCREST NURSING CE..**
- SARIMA: wMAPE Jan 10.73% Feb 4.5%; RMSE Jan 17.07 Feb 8.16; MAE Jan 14.36 Feb 6.7
- XGBoost: wMAPE Jan 12.02% Feb 4.53%; RMSE Jan 18.76 Feb 8.02; MAE Jan 16.09 Feb 6.75
- LSTM: wMAPE Jan 10.12% Feb 4.41%; RMSE Jan 16.11 Feb 8.25; MAE Jan 13.54 Feb 6.57

**105840 EMORY L BENNETT MEMO..**
- SARIMA: wMAPE Jan 9.19% Feb 8.48%; RMSE Jan 31.96 Feb 30.24; MAE Jan 27.48 Feb 24.7
- XGBoost: wMAPE Jan 5.92% Feb 4.83%; RMSE Jan 22.65 Feb 17.82; MAE Jan 17.71 Feb 14.06
- LSTM: wMAPE Jan 6.78% Feb 4.41%; RMSE Jan 24.7 Feb 17.92; MAE Jan 20.26 Feb 12.83

**105804 VIVO HEALTHCARE FORT..**
- SARIMA: wMAPE Jan 4.52% Feb 7.12%; RMSE Jan 8.26 Feb 15.49; MAE Jan 6.76 Feb 11.36
- XGBoost: wMAPE Jan 10.46% Feb 7.3%; RMSE Jan 18.31 Feb 13.53; MAE Jan 15.65 Feb 11.64
- LSTM: wMAPE Jan 4.19% Feb 5.47%; RMSE Jan 8.0 Feb 12.52; MAE Jan 6.27 Feb 8.72

**105803 TERRACE OF HIALEAH, ..**
- SARIMA: wMAPE Jan 7.75% Feb 12.43%; RMSE Jan 43.33 Feb 74.76; MAE Jan 38.25 Feb 63.91
- XGBoost: wMAPE Jan 4.09% Feb 4.23%; RMSE Jan 24.41 Feb 29.0; MAE Jan 20.17 Feb 21.76
- LSTM: wMAPE Jan 6.67% Feb 8.04%; RMSE Jan 37.52 Feb 48.72; MAE Jan 32.93 Feb 41.37

**105001 BEDROCK REHABILITATI..**
- SARIMA: wMAPE Jan 1.9% Feb 1.38%; RMSE Jan 4.52 Feb 3.46; MAE Jan 3.39 Feb 2.44
- XGBoost: wMAPE Jan 5.63% Feb 6.05%; RMSE Jan 11.19 Feb 11.4; MAE Jan 10.04 Feb 10.7
- LSTM: wMAPE Jan 2.88% Feb 2.72%; RMSE Jan 6.2 Feb 5.6; MAE Jan 5.13 Feb 4.8

**105762 PROSPER HEALTH AND R..**
- SARIMA: wMAPE Jan 3.35% Feb 2.09%; RMSE Jan 8.29 Feb 5.22; MAE Jan 6.79 Feb 4.21
- XGBoost: wMAPE Jan 9.55% Feb 9.65%; RMSE Jan 21.2 Feb 20.04; MAE Jan 19.33 Feb 19.45
- LSTM: wMAPE Jan 4.67% Feb 7.53%; RMSE Jan 10.6 Feb 15.96; MAE Jan 9.45 Feb 15.19

**105712 ALHAMBRA HEALTHCARE ..**
- SARIMA: wMAPE Jan 14.91% Feb 25.13%; RMSE Jan 23.49 Feb 32.07; MAE Jan 20.55 Feb 31.74
- XGBoost: wMAPE Jan 10.15% Feb 3.47%; RMSE Jan 17.17 Feb 5.23; MAE Jan 13.99 Feb 4.39
- LSTM: wMAPE Jan 9.75% Feb 4.03%; RMSE Jan 16.66 Feb 6.42; MAE Jan 13.44 Feb 5.09

**105718 ASPIRE AT CENTRAL PA..**
- SARIMA: wMAPE Jan 4.18% Feb 3.42%; RMSE Jan 11.24 Feb 9.48; MAE Jan 9.91 Feb 8.01
- XGBoost: wMAPE Jan 3.1% Feb 3.84%; RMSE Jan 9.57 Feb 10.74; MAE Jan 7.35 Feb 8.98
- LSTM: wMAPE Jan 3.03% Feb 2.8%; RMSE Jan 9.0 Feb 7.55; MAE Jan 7.17 Feb 6.55
