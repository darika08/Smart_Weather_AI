"""Open-Meteo client functions for Smart_Weather_AI."""
from datetime import date
import requests
import pandas as pd

GEO_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"


def search_city(name: str) -> list[dict]:
    if not name or not name.strip():
        return []
    response = requests.get(GEO_URL, params={"name": name.strip(), "count": 8, "language": "en", "format": "json"}, timeout=15)
    response.raise_for_status()
    return response.json().get("results", [])


def get_weather(latitude: float, longitude: float) -> dict:
    params = {
        "latitude": latitude, "longitude": longitude, "timezone": "auto", "forecast_days": 7,
        "current": "temperature_2m,relative_humidity_2m,apparent_temperature,is_day,precipitation,weather_code,cloud_cover,pressure_msl,wind_speed_10m,wind_direction_10m,wind_gusts_10m",
        "hourly": "temperature_2m,precipitation_probability,precipitation,relative_humidity_2m,wind_speed_10m",
        "daily": "weather_code,temperature_2m_max,temperature_2m_min,sunrise,sunset,uv_index_max,precipitation_probability_max,precipitation_sum",
    }
    response = requests.get(FORECAST_URL, params=params, timeout=20)
    response.raise_for_status()
    return response.json()


def get_historical_weather(latitude: float, longitude: float, start: date, end: date) -> pd.DataFrame:
    params = {
        "latitude": latitude, "longitude": longitude, "start_date": str(start), "end_date": str(end),
        "timezone": "auto",
        "daily": "temperature_2m_mean,temperature_2m_max,temperature_2m_min,precipitation_sum,relative_humidity_2m_mean,wind_speed_10m_max,wind_gusts_10m_max,pressure_msl_mean",
    }
    response = requests.get(ARCHIVE_URL, params=params, timeout=45)
    response.raise_for_status()
    payload = response.json()
    daily = payload.get("daily")
    if not daily or "time" not in daily:
        raise ValueError("The archive returned no daily observations for this location and date range.")
    frame = pd.DataFrame(daily).rename(columns={"time": "date"})
    return clean_observations(frame)


def clean_observations(frame: pd.DataFrame) -> pd.DataFrame:
    """Normalize Open-Meteo daily observations; remove duplicate dates and invalid extremes."""
    result = frame.copy()
    result["date"] = pd.to_datetime(result["date"], errors="coerce")
    for column in result.columns:
        if column != "date":
            result[column] = pd.to_numeric(result[column], errors="coerce")
    result = result.dropna(subset=["date"]).sort_values("date").drop_duplicates("date", keep="last")
    bounds = {
        "temperature_2m_mean": (-90, 65), "temperature_2m_max": (-90, 70), "temperature_2m_min": (-100, 60),
        "precipitation_sum": (0, 2000), "relative_humidity_2m_mean": (0, 100),
        "wind_speed_10m_max": (0, 400), "wind_gusts_10m_max": (0, 500), "pressure_msl_mean": (800, 1100),
    }
    for column, (low, high) in bounds.items():
        if column in result:
            result.loc[~result[column].between(low, high), column] = float("nan")
    # A daily maximum below its minimum is invalid; null both rather than silently swapping.
    if {"temperature_2m_max", "temperature_2m_min"}.issubset(result.columns):
        invalid = result["temperature_2m_max"] < result["temperature_2m_min"]
        result.loc[invalid, ["temperature_2m_max", "temperature_2m_min"]] = float("nan")
    return result.reset_index(drop=True)


def weather_description(code: int | float | None) -> tuple[str, str]:
    descriptions = {
        0: ("Clear sky", "☀️"), 1: ("Mainly clear", "🌤️"), 2: ("Partly cloudy", "⛅"), 3: ("Overcast", "☁️"),
        45: ("Fog", "🌫️"), 48: ("Rime fog", "🌫️"), 51: ("Light drizzle", "🌦️"), 53: ("Drizzle", "🌦️"), 55: ("Dense drizzle", "🌧️"),
        61: ("Light rain", "🌧️"), 63: ("Rain", "🌧️"), 65: ("Heavy rain", "🌧️"), 71: ("Light snow", "🌨️"), 73: ("Snow", "🌨️"), 75: ("Heavy snow", "❄️"),
        80: ("Rain showers", "🌦️"), 81: ("Showers", "🌧️"), 82: ("Heavy showers", "⛈️"), 95: ("Thunderstorm", "⛈️"), 96: ("Thunderstorm with hail", "⛈️"), 99: ("Thunderstorm with heavy hail", "⛈️"),
    }
    try:
        return descriptions.get(int(code), ("Variable conditions", "🌡️"))
    except (TypeError, ValueError):
        return ("Conditions unavailable", "🌡️")
