# Smart_Weather_AI

A focused AIML internship project for exploring weather conditions, historical trends, and transparent next-day temperature model estimates.

## Problem statement and objectives

Weather data is easy to retrieve but harder to interpret consistently. Smart_Weather_AI combines current conditions, provider forecasts, historical context, and an explainable model evaluation workflow. The objectives are to integrate a real weather API, clean daily observations, compare time-aware models, and communicate clearly which numbers come from a forecast provider and which come from local ML models.

## Features

- Location search through Open-Meteo Geocoding.
- Current conditions and seven-day forecast, with hourly and daily Plotly charts.
- Historical daily analysis with temperature and rainfall trends, summary statistics, and CSV download.
- Next-day mean temperature model comparison using Random Forest, Gradient Boosting, and scaled KNN.
- Chronological 80/20 train/test split, with MAE, RMSE, R², and persistence baseline.
- K-Means grouping of historical daily weather conditions.
- Current-condition risk thresholds with clear limitations.
- Responsive Streamlit layout and actionable service errors.

## Technology and architecture

Python, Streamlit, Pandas, NumPy, scikit-learn, Plotly, Requests, and Open-Meteo. `app.py` provides the dashboard; `utils/weather.py` contains API and data-cleaning functions; `utils/modeling.py` contains leakage-aware model evaluation and clustering. `data/legacy_climate_sample.csv` preserves the original sample dataset for provenance only.

## Data sources and provenance

- Open-Meteo Geocoding API: location lookup.
- Open-Meteo Forecast API: current conditions and provider-produced forecasts.
- Open-Meteo Archive API: historical daily reanalysis observations.
- The original `climate_data.csv` contained 1,000 synthetic teaching rows generated in code. The upgraded app carries it as `data/legacy_climate_sample.csv`, labels it synthetic, and does not use it as observed training data.

Archive reanalysis is not necessarily direct station measurement. API calls require internet access. Consult Open-Meteo's current terms and attribution requirements before redistributing outputs: https://open-meteo.com/en/terms

## Machine learning

The target is the following day's mean temperature. Same-day weather measurements form each input row; the target is shifted one day forward. Rows are ordered by date and split at 80%, so the later period is held out. Median imputation is fit only inside the model pipeline on training data; KNN also scales features. The persistence baseline uses the current day's mean temperature as the next-day estimate.

The dashboard computes actual location-specific holdout MAE, RMSE, and R² at runtime. Results depend on the chosen city and available historical data, so no fixed score is claimed here. Compare model scores with the persistence baseline; a lower error than persistence is evidence of value on that holdout, not proof of general forecast skill. K-Means uses standardized historical temperature, precipitation, humidity, and wind; cluster IDs are arbitrary group labels. ANN was removed because the original ANN was trained on artificial rows and did not establish value for weather observations.

## Installation on Windows

1. Install Python 3.10 or later and open PowerShell.
2. Change into the `Smart_Weather_AI_Upgraded` folder.
3. Create and activate an environment:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

4. Start the dashboard:

```powershell
python -m streamlit run app.py
```

5. Open the local address printed by Streamlit, usually `http://localhost:8501`.

No API key is required. The app needs an internet connection for location, live, forecast, and history pages. If the Archive API is unavailable, historical model evaluation cannot run; the application shows an error instead of using synthetic observations.

## Testing and observed results

The evaluation page reports scores produced from the selected location's returned archive data at runtime. See that page for the actual MAE, RMSE, and R². Automated checks should cover data normalization, date ordering, chronological splitting, model metrics, clustering, API errors, and a Streamlit startup smoke check. Network-dependent behavior can vary with service availability.

## Limitations

- Provider forecasts and project ML estimates answer different questions and are displayed separately.
- Next-day model estimates are educational and are not official forecasts or safety guidance.
- Daily archive data can be incomplete and is reanalysis rather than guaranteed station data.
- Model performance is location-specific and evaluated on one temporal holdout; seasonal, spatial, and operational validation would be needed for stronger claims.
- Weather risk flags use simple thresholds and are not a warning service.

## Internship demonstration guide

1. Search for a city and show current conditions and the seven-day provider forecast.
2. Explain that historical analysis uses Open-Meteo Archive reanalysis.
3. Open ML evaluation and explain the shifted next-day target and chronological split.
4. Compare MAE/RMSE/R² for the three models against persistence, noting that holdout performance is location-specific.
5. Show K-Means groups and describe the features; emphasize that cluster IDs do not denote official climate zones.
6. State the distinction: Open-Meteo forecast values come from the provider; next-day ML estimates come from locally trained scikit-learn models.

## Future enhancements

Add rolling-origin evaluation across multiple cutoffs, compare multiple locations and seasons, and record API provenance and retrieval time for reproducibility.

### Verification run (13 Dec 2026, Coimbatore)

A live check retrieved a geocoding result, current weather and all seven daily forecast entries. The historical API returned 496 daily rows from 31 Jul 2025 onward for the requested 500-day interval. After chronological 80/20 splitting, the test set contained 99 days. Observed scores (°C for MAE/RMSE): persistence MAE **0.51**, RMSE **0.68**, R² **0.70**; Gradient Boosting **0.57**, **0.74**, **0.65**; Random Forest **0.62**, **0.79**, **0.59**; scaled KNN **0.71**, **0.87**, **0.51**. Persistence performed best in this run. Scores may vary as the archive grows or changes.

Data cleanup, duplicate-date handling, chronological model training, all three model evaluations, K-Means grouping, Open-Meteo search, current conditions, seven-day forecast, historical retrieval, and no-match search behavior were exercised. Python source compilation passed. The Streamlit server started successfully on localhost:8765, its health endpoint returned `ok`, and Streamlit AppTest executed the Live & forecast, History & trends, ML evaluation, and About sections with zero application exceptions. The terminal emitted a Windows Unicode display issue when printing an emoji title in the test harness; the dashboard script itself completed without exceptions.


