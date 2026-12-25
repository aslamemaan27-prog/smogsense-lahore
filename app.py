import pandas as pd, streamlit as st, plotly.graph_objects as go
from pathlib import Path

st.set_page_config(page_title="SmogSense Lahore", page_icon="🌫️", layout="wide")
D = Path(__file__).parent / "data"
TZ = "Asia/Karachi"
PURPLE, AMBER, GREY = "#4D2C7D", "#E8A317", "#8A8A99"
CLASS_STYLE = {"corroborated_event": ("#2E8B57", "Corroborated: other station also rose"),
               "station_specific_anomaly": ("#C0392B", "Station-specific: other station did not rise, or frozen value"),
               "uncertain": (AMBER, "Uncertain: not enough evidence")}

@st.cache_data
def load():
    f = pd.read_csv(D / "forecasts.csv", parse_dates=["input_date"])
    h = {s: pd.read_csv(D / f"hourly_{s}.csv") for s in ["embassy", "clarity"]}
    for s in h:
        h[s]["time"] = pd.to_datetime(h[s]["time"], utc=True).dt.tz_convert(TZ)
    e = pd.read_csv(D / "events.csv")
    e["start"] = pd.to_datetime(e["start"], utc=True).dt.tz_convert(TZ)
    e["end"] = pd.to_datetime(e["end"], utc=True).dt.tz_convert(TZ)
    return f, h, e

fc, hourly, events = load()

st.title("SmogSense Lahore")
st.caption("Sensor-quality-aware next-day PM2.5 forecasting. Historical research prototype, not an official health or regulatory alert service.")

with st.sidebar:
    st.header("Choose a day")
    station = st.radio("Station", ["embassy", "clarity"], format_func=lambda s: {"embassy": "US Embassy (OpenAQ)", "clarity": "Clarity (OpenAQ)"}[s])
    f = fc[fc.station == station].sort_values("input_date")
    kind = st.selectbox("Period", ["Held-out test days", "Validation days", "Training days", "All days"], index=0)
    sel = {"Held-out test days": "test", "Validation days": "validation", "Training days": "train"}.get(kind)
    pool = f if sel is None else f[f.split == sel]
    dates = list(pool.input_date.dt.date)
    day = st.select_slider("Input day", options=dates, value=dates[len(dates) // 2]) if len(dates) > 1 else dates[0]
    st.markdown("---")
    st.caption("The forecast is for the **next** local calendar day's mean PM2.5, made from the chosen input day and earlier days.")

row = f[f.input_date.dt.date == day].iloc[0]
split_note = {"train": "Training day: the model has already seen this period, so accuracy here is optimistic.",
              "validation": "Validation day: used while developing the model.",
              "test": "Held-out test day: not used for training or tuning.",
              "not evaluated": "Day not used in evaluation (insufficient valid readings in the target)."}[row.split]
st.info(split_note)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Forecast, next day mean", f"{row.forecast:.0f} µg/m³")
c2.metric("Input day mean (persistence)", f"{row.pm25_today:.0f} µg/m³")
if pd.notna(row.observed_next_day):
    c3.metric("Observed next day", f"{row.observed_next_day:.0f} µg/m³")
    c4.metric("Forecast error", f"{row.forecast - row.observed_next_day:+.0f} µg/m³")
else:
    c3.metric("Observed next day", "not available"); c4.metric("Forecast error", "n/a")
st.caption("WHO 2021 24-hour guideline for PM2.5: 15 µg/m³. Forecast is shown separately from measured values.")

t0 = pd.Timestamp(day, tz=TZ) - pd.Timedelta(days=1); t1 = pd.Timestamp(day, tz=TZ) + pd.Timedelta(days=2)
h = hourly[station]; h = h[(h.time >= t0) & (h.time < t1)]
other = "clarity" if station == "embassy" else "embassy"
ho = hourly[other]; ho = ho[(ho.time >= t0) & (ho.time < t1)]

fig = go.Figure()
fig.add_trace(go.Scatter(x=h.time, y=h.pm25, mode="lines", name=f"{station.title()} (measured)", line=dict(color=PURPLE, width=2), hovertemplate="%{y:.0f} µg/m³"))
if len(ho):
    fig.add_trace(go.Scatter(x=ho.time, y=ho.pm25, mode="lines", name=f"{other.title()} (second station)", line=dict(color=AMBER, width=1.5, dash="dot"), hovertemplate="%{y:.0f} µg/m³"))
ev = events[(events.station == station) & (events.end >= t0) & (events.start < t1)]
for cls, (col, label) in CLASS_STYLE.items():
    e = ev[ev.evidence_class == cls]
    if len(e):
        fig.add_trace(go.Scatter(x=e.start, y=e.peak, mode="markers", name=label, marker=dict(color=col, size=11, symbol="diamond", line=dict(color="white", width=1)),
                                 text=e.reasons, hovertemplate="%{x}<br>%{y:.0f} µg/m³<br>%{text}<extra></extra>"))
next_mid = pd.Timestamp(day, tz=TZ) + pd.Timedelta(days=1, hours=12)
fig.add_trace(go.Scatter(x=[next_mid], y=[row.forecast], mode="markers", name="Forecast (next-day mean)", marker=dict(color="#1F77B4", size=15, symbol="star")))
if pd.notna(row.observed_next_day):
    fig.add_trace(go.Scatter(x=[next_mid], y=[row.observed_next_day], mode="markers", name="Observed next-day mean", marker=dict(color="black", size=11, symbol="circle-open", line=dict(width=2))))
fig.add_hline(y=15, line_dash="dash", line_color=GREY, annotation_text="WHO 24 h guideline", annotation_position="bottom right")
fig.add_vrect(x0=pd.Timestamp(day, tz=TZ) + pd.Timedelta(days=1), x1=t1, fillcolor=GREY, opacity=0.08, line_width=0, annotation_text="forecast day", annotation_position="top left")
fig.update_layout(height=440, margin=dict(l=10, r=10, t=30, b=10), yaxis_title="PM2.5 (µg/m³)", legend=dict(orientation="h", y=-0.2), hovermode="x unified")
st.plotly_chart(fig, width="stretch")

st.subheader("Data-quality flags in this window")
if len(ev):
    t = ev[["start", "kind", "peak", "evidence_class", "reasons"]].copy()
    t["start"] = t.start.dt.strftime("%Y-%m-%d %H:%M"); t["peak"] = t.peak.round(0)
    t.columns = ["Time", "Pattern", "Reading (µg/m³)", "Evidence class", "Reason"]
    st.dataframe(t, hide_index=True, width="stretch")
else:
    st.write("No suspicious readings flagged in this window.")
st.caption("Flags are warnings and uncertain judgements, never confirmed sensor failures. A high reading is a candidate extreme, not a verified pollution event. "
           "Second-station evidence exists only where the Embassy and Clarity records overlap (Jan 2024 to Feb 2025); elsewhere events stay 'uncertain'.")

with st.expander("How to read this page"):
    st.markdown("""
- **Forecast** is made by a gradient-boosted tree model (XGBoost) from the input day's PM2.5, recent averages, weather and season. Its error is large on high-pollution days, and its overall gain over simply repeating today's value is modest.
- **Flags** come from simple shape rules (frozen repeated values, isolated spikes that reverse quickly) compared with the second station.
- **Nothing is deleted or changed** in the measured line above; flags are shown on top of the raw readings.
- Data: OpenAQ PM2.5 (Embassy and Clarity stations) and Open-Meteo historical weather.
""")
