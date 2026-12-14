from datetime import date, timedelta
import requests
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st
from utils.weather import search_city, get_weather, get_historical_weather, weather_description
from utils.modeling import evaluate_models, classify_climate

st.set_page_config(page_title="Smart_Weather_AI | Weather Intelligence", page_icon="🌦️", layout="wide")

st.markdown("""
<style>
:root { --ink:#173944; --teal:#087f8c; --sky:#eaf3f6; --muted:#4b626b; --line:#d6e2e8; }
.stApp { background:#f3f7f9; color:var(--ink); }
.block-container { max-width:1480px; padding-top:1.25rem; padding-bottom:3rem; }
.stApp h1,.stApp h2,.stApp h3 { color:var(--ink) !important; letter-spacing:-.02em; }
.stApp p,.stApp li,.stApp label,.stApp [data-testid="stCaptionContainer"] { color:#405963; }
.stApp [data-testid="stCaptionContainer"] { color:#536b74; }
[data-testid="stHeader"] { background:rgba(243,247,249,.96); }
[data-testid="stMetric"] { min-height:112px; background:#fff; border:1px solid var(--line); border-radius:14px; padding:16px 18px; box-shadow:0 2px 8px rgba(23,57,68,.04); }
[data-testid="stMetricLabel"] { color:#4b626b !important; font-size:.9rem; font-weight:600; white-space:normal !important; overflow:visible !important; }
[data-testid="stMetricValue"] { color:#123b46 !important; font-size:clamp(1.2rem, 2vw, 1.7rem) !important; line-height:1.2; white-space:normal !important; overflow:visible !important; text-overflow:clip !important; }
[data-testid="stMetricValue"] > div { white-space:normal !important; overflow:visible !important; }
[data-testid="stSidebar"] { background:#153e49; }
[data-testid="stSidebar"] h1,[data-testid="stSidebar"] h2,[data-testid="stSidebar"] h3,[data-testid="stSidebar"] p,[data-testid="stSidebar"] label,[data-testid="stSidebar"] span,[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] { color:#f3f8fa !important; }
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] { color:#d4e5e9 !important; }
[data-testid="stSidebar"] [role="radiogroup"] label { color:#f3f8fa !important; font-weight:600; }
[data-testid="stSidebar"] input { background:#fff; color:#173944; }
[data-testid="stSidebar"] [data-baseweb="select"] * { color:#173944; }
[data-testid="stSidebar"] button { color:#fff; }
[data-testid="stSidebar"] [data-testid="stFormSubmitButton"] button,[data-testid="stSidebar"] .stButton button { background:#087f8c; border:1px solid #54b7c0; }
[data-testid="stSidebar"] [data-testid="stFormSubmitButton"] button p,[data-testid="stSidebar"] .stButton button p { color:#fff !important; }
[data-testid="stDataFrame"] { border:1px solid var(--line); border-radius:10px; }
</style>
""", unsafe_allow_html=True)

weather_theme = pio.templates["plotly_white"]
weather_theme.layout.update(
    paper_bgcolor="#ffffff", plot_bgcolor="#ffffff",
    font=dict(family="Inter, Segoe UI, sans-serif", color="#294650", size=13),
    colorway=["#087f8c", "#e17b48", "#527ca4", "#75a989", "#8c73ad"],
    title=dict(font=dict(color="#173944", size=17)),
    xaxis=dict(gridcolor="#e8eef1", linecolor="#cbd8de", zerolinecolor="#d9e3e8", title_font=dict(color="#405963"), tickfont=dict(color="#526973")),
    yaxis=dict(gridcolor="#e8eef1", linecolor="#cbd8de", zerolinecolor="#d9e3e8", title_font=dict(color="#405963"), tickfont=dict(color="#526973")),
    legend=dict(font=dict(color="#405963"), bgcolor="rgba(255,255,255,.88)"),
)
pio.templates["smart_weather"] = weather_theme

st.title("🌦️ Smart_Weather_AI")
st.caption("Weather intelligence built on Open-Meteo observations, forecasts, and transparent machine learning.")

with st.sidebar:
    st.header("Location")
    with st.form("location_search"):
        query = st.text_input("Search city or place", "Coimbatore")
        submit = st.form_submit_button("Find locations", width="stretch")
    if "location" not in st.session_state:
        st.session_state.location = {"name":"Coimbatore", "admin1":"Tamil Nadu", "country":"India", "latitude":11.0168, "longitude":76.9558}
    if submit:
        try:
            matches = search_city(query)
            if not matches:
                st.warning("No matching locations found. Try adding a region or country.")
            else:
                st.session_state.matches = matches
        except requests.RequestException as exc:
            st.error(f"Location search failed: {exc}")
    if st.session_state.get("matches"):
        matches = st.session_state.matches
        labels = [", ".join(str(m.get(k,"")) for k in ("name","admin1","country") if m.get(k)) for m in matches]
        idx = st.selectbox("Choose a match", range(len(matches)), format_func=lambda i: labels[i])
        if st.button("Use this location", width="stretch"):
            st.session_state.location = matches[idx]
            del st.session_state.matches
            st.rerun()
    loc = st.session_state.location
    st.caption(f"Selected: {loc.get('name')} · {loc.get('country','')}")
    st.divider()
    page = st.radio("Dashboard", ["Live & forecast", "History & trends", "ML evaluation", "About"])

loc = st.session_state.location
label = ", ".join(str(loc.get(k,"")) for k in ("name","admin1","country") if loc.get(k))

@st.cache_data(ttl=600, show_spinner=False)
def cached_weather(lat, lon):
    return get_weather(lat, lon)

@st.cache_data(ttl=3600, show_spinner=False)
def cached_history(lat, lon, start, end):
    return get_historical_weather(lat, lon, date.fromisoformat(start), date.fromisoformat(end))


def load_history():
    end = date.today() - timedelta(days=5)
    start = end - timedelta(days=730)
    return cached_history(float(loc["latitude"]), float(loc["longitude"]), start.isoformat(), end.isoformat())

if page == "Live & forecast":
    st.subheader(label)
    try:
        with st.spinner("Loading current conditions and seven-day forecast…"):
            weather = cached_weather(float(loc["latitude"]), float(loc["longitude"]))
        current = weather.get("current", {})
        daily = weather.get("daily", {})
        desc, icon = weather_description(current.get("weather_code"))
        st.markdown(f"### {icon} {desc}  ·  Updated {current.get('time','')}")
        metrics = st.columns(5)
        items = [("Temperature", current.get("temperature_2m"), "°C"), ("Feels like", current.get("apparent_temperature"), "°C"), ("Humidity", current.get("relative_humidity_2m"), "%"), ("Wind", current.get("wind_speed_10m"), "km/h"), ("Pressure", current.get("pressure_msl"), "hPa")]
        for col, (name, value, unit) in zip(metrics, items):
            col.metric(name, f"{value} {unit}" if value is not None else "—")
        if daily.get("time"):
            forecast = pd.DataFrame({"Date":daily["time"], "High (°C)":daily.get("temperature_2m_max"), "Low (°C)":daily.get("temperature_2m_min"), "Rain (mm)":daily.get("precipitation_sum"), "Rain chance (%)":daily.get("precipitation_probability_max"), "Code":daily.get("weather_code")})
            forecast["Condition"] = forecast["Code"].map(lambda c: weather_description(c)[0])
            left, right = st.columns([1.4,1])
            with left:
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=forecast.Date,y=forecast["High (°C)"],name="High",mode="lines+markers",line=dict(color="#e47b43"),fill=None))
                fig.add_trace(go.Scatter(x=forecast.Date,y=forecast["Low (°C)"],name="Low",mode="lines+markers",line=dict(color="#3289a0"),fill="tonexty",fillcolor="rgba(50,137,160,.12)"))
                fig.update_layout(title="7-day temperature forecast",yaxis_title="°C",hovermode="x unified",template="smart_weather",margin=dict(l=10,r=10,t=55,b=10))
                st.plotly_chart(fig,width="stretch")
            with right:
                fig = px.bar(forecast,x="Date",y="Rain (mm)",color="Rain (mm)",color_continuous_scale="Blues",title="Forecast precipitation")
                fig.update_layout(template="smart_weather",margin=dict(l=10,r=10,t=55,b=10),coloraxis_showscale=False)
                st.plotly_chart(fig,width="stretch")
            st.dataframe(forecast.drop(columns="Code"),hide_index=True,width="stretch")
            st.caption("Forecast values come directly from Open-Meteo. They are separate from the project’s ML estimates.")
        hourly = weather.get("hourly", {})
        if hourly.get("time"):
            h = pd.DataFrame({"Time":hourly["time"],"Temperature (°C)":hourly["temperature_2m"],"Rain probability (%)":hourly["precipitation_probability"]}).head(48)
            st.plotly_chart(px.line(h,x="Time",y=["Temperature (°C)","Rain probability (%)"],title="Next 48 hours",template="smart_weather"),width="stretch")
        code = current.get("weather_code")
        risks=[]
        if current.get("wind_speed_10m",0) >= 50: risks.append("Strong wind conditions")
        if current.get("precipitation",0) >= 20: risks.append("Heavy precipitation currently reported")
        if code in (65,82,95,96,99): risks.append("Heavy rain or thunderstorm conditions")
        if current.get("temperature_2m",0) >= 40: risks.append("Very high temperature")
        st.subheader("Weather risk check")
        if risks:
            st.warning(" · ".join(risks))
        else:
            st.success("No high-risk threshold was triggered by the available current conditions.")
    except (requests.RequestException, ValueError, KeyError) as exc:
        st.error(f"Weather service is temporarily unavailable: {exc}")
        st.info("Check your internet connection and retry. The dashboard does not substitute simulated live weather.")

elif page == "History & trends":
    st.subheader(f"Historical weather · {label}")
    st.caption("Open-Meteo Archive daily reanalysis. These are modeled historical estimates, not necessarily local station measurements.")
    default_end = date.today() - timedelta(days=5)
    default_start = default_end - timedelta(days=730)
    range_left, range_right = st.columns(2)
    start_date = range_left.date_input("Start date", value=default_start, max_value=default_end - timedelta(days=1), key="history_start")
    end_date = range_right.date_input("End date", value=default_end, min_value=start_date + timedelta(days=1), max_value=default_end, key="history_end")
    try:
        with st.spinner("Retrieving historical observations…"):
            hist = cached_history(float(loc["latitude"]), float(loc["longitude"]), start_date.isoformat(), end_date.isoformat())
        st.caption(f"{len(hist):,} daily records returned · {hist.date.min().date()} to {hist.date.max().date()}")
        fields = [c for c in ["temperature_2m_mean","temperature_2m_max","temperature_2m_min","precipitation_sum"] if c in hist]
        temp = [c for c in fields if "temperature" in c]
        if temp:
            st.plotly_chart(px.line(hist,x="date",y=temp,title="Historical temperature trends",labels={"date":"Date","value":"Temperature (°C)"},template="smart_weather"),width="stretch")
        if "precipitation_sum" in hist:
            st.plotly_chart(px.area(hist,x="date",y="precipitation_sum",title="Daily precipitation",labels={"date":"Date","precipitation_sum":"mm"},template="smart_weather"),width="stretch")
        available = [c for c in ["temperature_2m_mean","precipitation_sum","relative_humidity_2m_mean","wind_speed_10m_max"] if c in hist]
        st.markdown("**Summary statistics**")
        st.dataframe(hist[available].describe().T.round(2),width="stretch")
        st.download_button("Download historical CSV",hist.to_csv(index=False).encode(),"smart_weather_ai_historical.csv","text/csv")
        with st.expander("View daily records"):
            st.dataframe(hist,width="stretch",hide_index=True)
    except (requests.RequestException, ValueError, KeyError) as exc:
        st.error(f"Historical data could not be loaded: {exc}")

elif page == "ML evaluation":
    st.subheader("Next-day temperature model")
    st.markdown("Models estimate the next day’s mean temperature from the current day’s weather observations. Evaluation uses a chronological 80/20 holdout; no future rows enter training. These are project ML estimates, not Open-Meteo forecasts.")
    try:
        with st.spinner("Loading observations and evaluating models…"):
            hist = load_history()
            scores, models, test_predictions = evaluate_models(hist)
            clustered, profile = classify_climate(hist)
        st.caption(f"Training window: {len(hist):,} historical daily rows · chronological holdout: {len(test_predictions):,} days")
        st.dataframe(scores.round(3),hide_index=True,width="stretch")
        best = scores.iloc[0]
        st.info(f"Lowest holdout MAE: {best['Model']} · {best['MAE (°C)']:.2f} °C. Compare against the persistence baseline before interpreting model value.")
        choice=st.selectbox("Prediction series",["Persistence baseline",*models.keys()])
        choice_column = "persistence_baseline" if choice == "Persistence baseline" else choice
        chart_data = test_predictions[["date", "target_next_day_mean_temp", choice_column]].melt(
            id_vars="date", var_name="Series", value_name="Temperature (°C)"
        )
        chart_data["Series"] = chart_data["Series"].replace({"target_next_day_mean_temp": "Observed next-day mean", "persistence_baseline": "Persistence baseline"})
        st.plotly_chart(
            px.line(
                chart_data, x="date", y="Temperature (°C)", color="Series",
                title="Chronological test period: observed next-day temperature vs estimate",
                labels={"date":"Date"}, template="smart_weather"
            ), width="stretch"
        )
        st.markdown("### Climate grouping")
        st.caption("K-Means groups historical daily conditions using standardized temperature, rainfall, humidity, and wind. Cluster IDs are arbitrary and are not official climate zones.")
        c1,c2=st.columns([1.2,1])
        with c1:
            st.plotly_chart(px.scatter(clustered,x="temperature_2m_mean",y="precipitation_sum",color=clustered.climate_cluster.astype(str),hover_data=["date","relative_humidity_2m_mean","wind_speed_10m_max"],labels={"color":"Cluster","temperature_2m_mean":"Mean temp (°C)","precipitation_sum":"Rain (mm)"},title="Historical daily climate groups",template="smart_weather"),width="stretch")
        with c2:
            st.dataframe(profile.round(2),hide_index=True,width="stretch")
        with st.expander("Make a next-day estimate from current weather"):
            st.caption("Estimates are produced by the selected project model. Forecast provider values remain available on the Live & forecast page.")
            current = cached_weather(float(loc["latitude"]),float(loc["longitude"])).get("current",{})
            if st.button("Estimate from current conditions"):
                row={"temperature_2m_mean":current.get("temperature_2m"),"temperature_2m_min":current.get("temperature_2m"),"temperature_2m_max":current.get("temperature_2m"),"precipitation_sum":current.get("precipitation"),"relative_humidity_2m_mean":current.get("relative_humidity_2m"),"wind_speed_10m_max":current.get("wind_speed_10m"),"pressure_msl_mean":current.get("pressure_msl")}
                features=[c for c in ["temperature_2m_mean","temperature_2m_min","temperature_2m_max","precipitation_sum","relative_humidity_2m_mean","wind_speed_10m_max","pressure_msl_mean"] if c in hist and hist[c].notna().any()]
                import pandas as pd
                estimate=models["Random Forest"].predict(pd.DataFrame([{c:row.get(c) for c in features}]))[0]
                st.metric("Project ML next-day estimate",f"{estimate:.1f} °C")
    except requests.RequestException as exc:
        st.error(f"Open-Meteo historical data is required to train and evaluate models: {exc}")
    except ValueError as exc:
        st.warning(str(exc))

else:
    st.subheader("About Smart_Weather_AI")
    st.markdown("""
**Purpose.** An AIML internship project that combines weather retrieval, analysis, and transparent predictive modeling.

**Data sources.** Open-Meteo Geocoding for location search, Forecast API for current conditions and seven-day forecasts, and Archive API for daily historical reanalysis. The bundled `data/legacy_climate_sample.csv` is inherited from the original project and is a synthetic educational sample; it is not used to train upgraded models.

**Machine learning.** Random Forest, Gradient Boosting, and scaled KNN regressors predict next-day mean temperature from daily weather inputs. Models are scored with MAE, RMSE and R² on the later chronological 20% of observations. A persistence baseline provides context. K-Means clusters standardized observed conditions. ANN was omitted because the original synthetic dataset could not support a meaningful weather claim.

**Limitations.** Historical archive values are reanalysis estimates; results vary by location and data coverage. One location and a limited recent training period may not generalize. Next-day estimates are educational model outputs, not operational forecasts. Forecasts shown elsewhere are supplied by Open-Meteo.
""")

st.divider()
st.caption("Smart_Weather_AI · Python · Streamlit · Open-Meteo · scikit-learn · Plotly")




