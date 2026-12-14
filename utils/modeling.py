"""Leakage-aware model evaluation and climate grouping."""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsRegressor

FEATURES = ["temperature_2m_mean", "temperature_2m_min", "temperature_2m_max", "precipitation_sum", "relative_humidity_2m_mean", "wind_speed_10m_max", "pressure_msl_mean"]
TARGET = "target_next_day_mean_temp"


def supervised_frame(observations: pd.DataFrame) -> pd.DataFrame:
    data = observations.sort_values("date").copy()
    data[TARGET] = data["temperature_2m_mean"].shift(-1)
    return data.dropna(subset=[TARGET]).reset_index(drop=True)


def evaluate_models(observations: pd.DataFrame) -> tuple[pd.DataFrame, dict, pd.DataFrame]:
    data = supervised_frame(observations)
    available = [column for column in FEATURES if column in data and data[column].notna().any()]
    data = data.dropna(subset=[TARGET])
    if len(data) < 100:
        raise ValueError(f"At least 100 usable consecutive daily rows are needed; found {len(data)}.")
    split = int(len(data) * 0.8)
    train, test = data.iloc[:split], data.iloc[split:]
    X_train, X_test = train[available], test[available]
    y_train, y_test = train[TARGET], test[TARGET]
    candidates = {
        "Random Forest": RandomForestRegressor(n_estimators=180, min_samples_leaf=2, max_features=0.9, random_state=42, n_jobs=-1),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=140, learning_rate=0.04, max_depth=2, loss="huber", random_state=42),
        "KNN (scaled)": KNeighborsRegressor(n_neighbors=9, weights="distance"),
    }
    models, rows = {}, []
    for name, estimator in candidates.items():
        pipeline = make_pipeline(SimpleImputer(strategy="median"), StandardScaler() if name.startswith("KNN") else "passthrough", estimator)
        pipeline.fit(X_train, y_train)
        prediction = pipeline.predict(X_test)
        models[name] = pipeline
        rows.append({"Model": name, "MAE (°C)": mean_absolute_error(y_test, prediction), "RMSE (°C)": mean_squared_error(y_test, prediction) ** 0.5, "R²": r2_score(y_test, prediction)})
    baseline = test["temperature_2m_mean"].to_numpy()
    rows.append({"Model": "Persistence baseline", "MAE (°C)": mean_absolute_error(y_test, baseline), "RMSE (°C)": mean_squared_error(y_test, baseline) ** 0.5, "R²": r2_score(y_test, baseline)})
    test_result = test[["date", TARGET]].copy()
    test_result["persistence_baseline"] = baseline
    for name, model in models.items():
        test_result[name] = model.predict(X_test)
    return pd.DataFrame(rows).sort_values("MAE (°C)").reset_index(drop=True), models, test_result


def classify_climate(observations: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    features = [c for c in ["temperature_2m_mean", "precipitation_sum", "relative_humidity_2m_mean", "wind_speed_10m_max"] if c in observations and observations[c].notna().any()]
    subset = observations.dropna(subset=features).copy()
    if len(subset) < 30:
        raise ValueError("At least 30 complete daily rows are needed for climate grouping.")
    scaler = StandardScaler()
    values = scaler.fit_transform(subset[features])
    k = min(3, max(2, len(subset) // 30))
    labels = KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(values)
    subset["climate_cluster"] = labels
    profile = subset.groupby("climate_cluster")[features].mean().reset_index()
    return subset, profile
