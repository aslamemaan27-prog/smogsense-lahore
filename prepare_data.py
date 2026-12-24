"""Builds the small data files the dashboard needs. Run once (needs your raw SmogSenseData folder and Step 3 results).
python prepare_data.py <SmogSenseData folder> <Step3 smogsense_step3_outputs folder>"""
import sys, importlib.util, numpy as np, pandas as pd, xgboost as xgb
ROOTDIR, S3 = sys.argv[1], sys.argv[2]
spec = importlib.util.spec_from_file_location("s", "SmogSense_Step11_Spike_Investigation.py"); s = importlib.util.module_from_spec(spec)
s.ROOT = ROOTDIR; spec.loader.exec_module(s)
TZ = "Asia/Karachi"
emb, cla = s.load_openaq("embassyPM25"), s.load_openaq("CLARITYPM25")
for name, ser in [("embassy", emb), ("clarity", cla)]:
    ser.rename("pm25").dropna().to_csv(f"data/hourly_{name}.csv", index_label="time")
W = ['temperature_mean_c','humidity_mean_pct','pressure_mean_hpa','wind_speed_mean_ms','precipitation_sum_mm','wind_direction_sin_mean','wind_direction_cos_mean']
def feats(d):
    x = pd.DataFrame(index=d.index); x['pm25_today'] = d.pm25_mean_eligible
    for l in [1, 2, 7]: x[f'pm25_lag_{l}_days'] = d.pm25_mean_eligible.shift(l)
    for w in [3, 7]: x[f'pm25_trailing_{w}_day_mean'] = d.pm25_mean_eligible.rolling(w, min_periods=w).mean()
    for c in W: x[c] = d[c]
    p = 2*np.pi*(d.index.dayofyear-1)/365.25; x['season_sin'] = np.sin(p); x['season_cos'] = np.cos(p)
    return x.astype(float)
out = []
for st in ["embassy", "clarity"]:
    d = pd.read_csv(f"{S3}/{st}_daily_all_dates.csv"); d.index = pd.to_datetime(d.input_date_local, utc=True).dt.tz_convert(TZ); d = d.sort_index()
    split = {}
    for sp in ["train", "validation", "test"]:
        e = pd.read_csv(f"{S3}/{st}_{sp}_examples.csv")
        for t in pd.to_datetime(e.input_date_local, utc=True).dt.tz_convert(TZ): split[t] = sp
    m = xgb.XGBRegressor(); m.load_model(f"models/{st}_xgboost.json")
    X = feats(d); X = X[m.get_booster().feature_names]; ok = X.pm25_today.notna()
    f = pd.DataFrame({"station": st, "input_date": X.index.strftime("%Y-%m-%d"), "pm25_today": X.pm25_today.values}, index=X.index)
    f["forecast"] = np.nan; f.loc[ok, "forecast"] = m.predict(X[ok])
    f["observed_next_day"] = d.pm25_mean_eligible.shift(-1).values
    f["split"] = [split.get(t, "not evaluated") for t in X.index]
    out.append(f[ok].reset_index(drop=True))
pd.concat(out).round(2).to_csv("data/forecasts.csv", index=False)
print(pd.concat(out).groupby(["station", "split"]).size())
