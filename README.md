# WaterInsight — Residential Water Demand Prediction

WaterInsight estimates residential water use for California service areas using population, housing and weather. Where actual past consumption is available, it can also forecast demand using that history.

## Run the application

Use Python 3.11 or 3.12. Open the WaterInsight folder in your terminal:

```bash
python -m pip install -r requirements.txt
python -m streamlit run app/app.py
```

All trained models and results are included. Retraining is not required to open Streamlit.

## Project structure

```text
WaterInsight/
  app/                        Streamlit application and original style.css
  datasets/
    raw/                      Source extracts and data-quality audit
    processed/                Prepared dataset and data dictionary
  notebook/
    01_Data_Understanding.ipynb
    02_Exploratory_Data_Analysis.ipynb
    03_Data_Preprocessing.ipynb
    04_Feature_Engineering.ipynb
    05_Historical_Forecast_Training.ipynb
    06_Water_Demand_Estimation_Training.ipynb
    07_Final_Prediction.ipynb
  models/
    forecast_candidates/      Five individually trained models
    estimation_candidates/    Five individually trained models
    forecast_model.joblib      Selected historical forecasting model
    estimation_model.joblib     Selected eight-input estimation model
    model_metadata.json       Feature order, parameters and input ranges
  results/
    forecast_model_comparison.csv
    estimation_model_comparison.csv
    forecast_test_score.csv
    estimation_test_score.csv
    forecast_baseline_comparison.csv
    anomaly_scores.csv
  DATA_SOURCES.md
  README.md
  requirements.txt
```

## Notebooks — run in order

Open Jupyter from the `notebook` folder so simple relative paths such as `../datasets/processed/residential_water.csv` work.

1. **Data Understanding:** dataset scope, variables and target units.
2. **Exploratory Data Analysis:** consumption, housing and weather patterns.
3. **Data Preprocessing:** verify clean records, housing shares, targets and earlier-month history.
4. **Feature Engineering:** derive model features, without requiring extra manual inputs.
5. **Historical Forecast Training:** train five candidates separately; save each, compare MAE/RMSE/R², select the model and test it.
6. **Water Demand Estimation Training:** train another five candidates with eight original inputs; save each, compare MAE/RMSE/R², select the model and test it.
7. **Final Prediction:** load the two saved models, demonstrate both prediction modes and convert units.

The supplied prepared dataset and metadata are used as starting files. Notebooks 05 and 06 regenerate the respective model files, comparison tables and test scores (notebook 05 also uses the supplied selected estimation model to make the same-record baseline comparison); run both before reopening Streamlit after retraining. The entire GIS source-merge pipeline is not included. The feature formulas appear directly in the notebooks and app.py. No separate project utility module is required.

## Prediction inputs

| Mode | Inputs | When to use |
|---|---:|---|
| Water Demand Estimation | 8 | Preliminary estimate for an area without past consumption |
| Historical Demand Forecasting | 10 | Forecast for an area with real previous consumption |

Original eight: population, occupied households, single-family housing %, small multifamily %, apartment %, average monthly temperature (°C), rainfall (mm), humidity (%). Housing percentages must sum to 100%.

Forecasting adds same-month-last-year use and the arithmetic mean of the preceding 12 monthly rates, both in litres/person/day. The historical m³ converter uses actual historical population and days. Annual conversion is an approximation; use the exact monthly-rate mean if possible.

## Model logic

- Estimation: eight inputs become 14 features. The candidate predicts litres per household per day; divide by household size to get litres/person/day.
- Forecasting: ten inputs become 17 features. The candidate predicts the log change from last year's same-month per-person rate. Multiply last year's rate by the exponential of the predicted log change.
- Per-household litres/day = per-person litres/day × average household size.
- Daily litres = per-person litres/day × population.
- Daily m³ = daily litres ÷ 1,000.
- Standardized 30-day m³ = daily m³ × 30.

These are related measurements of the same estimated consumption, not independent prediction targets.

## Model evaluation

Only MAE, RMSE and R² are used for model comparison. MAE and RMSE are in L/person/day; lower is better. Higher R² is better, but R² is not percentage accuracy.

For forecasting, compare five candidates using the mean of the three-seed area-disjoint validation metrics and forward-2026 validation metrics, as in the verified project. For estimation, compare five candidates using five-fold area-disjoint development validation. The selected model is based on development R², not on reserved test scores. For forecasting, Extra Trees (0.8638), regularized Linear Regression (0.8637) and Gradient Boosting (0.8636) are effectively tied. Extra Trees is retained because it is numerically highest; these differences do not establish meaningful superiority.

The final benchmark uses pre-2026 development fitting and reserved 2026 records. The two modes cover different eligible test sets. The reserved areas were examined in earlier research, so this is not a wholly new independent test.

### Final reserved-area 2026 test scores

| Prediction mode | Selected model | Test records | MAE | RMSE | R² |
|---|---|---:|---:|---:|---:|
| Historical Demand Forecasting | Extra Trees | 180 | 45.86 | 71.85 | 0.9275 |
| Water Demand Estimation | Extra Trees | 193 | 153.69 | 218.77 | 0.4262 |


### Same-record comparison: what does forecasting add?

All three methods are evaluated on the same 180 reserved 2026 records from 19 of the 20 reserved areas. CA1510029 lacks June–September reports and does not have eligible forecast history. The eight-input model is fitted on pre-2026 development rows and the simple baseline repeats the observed rate from the same month last year without a trained model.

| Method | MAE (L/person/day) | RMSE (L/person/day) | R² |
|---|---:|---:|---:|
| Water Demand Estimation (8 inputs) | 140.67 | 192.71 | 0.4786 |
| Same month last year (no model) | 48.77 | 78.41 | 0.9137 |
| Historical forecast (Extra Trees) | 45.86 | 71.85 | 0.9275 |

Most of the gain comes from actual consumption history. Extra Trees adds a learned adjustment, reducing MAE by approximately 6% compared with simply repeating last year's same-month use. The full estimation test above still covers 193 records; its score is not replaced.

## Limitations

- This project represents California residential consumption, not commercial or industrial demand. Performance elsewhere is unverified.
- Household counts are estimated from geographic sources rather than individual meters.
- Forecasting requires genuine past consumption records and supplied weather; it does not model sudden restrictions or price changes.
- Estimation without history is indicative and less reliable. The indicative per-person range contained the recorded value on 52% of estimation test rows (193) and 77% of forecast test rows (180). These are observed test coverages, not guaranteed confidence or supply-capacity limits.
- The 30-day output is a standardized daily-rate projection, not a particular calendar-month forecast.

See DATA_SOURCES.md for provenance and preparation.
