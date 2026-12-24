"""
SmogSense Step 11 - Spike investigation: is a suspicious reading a sensor error or a real event?

Run in Colab/Jupyter or:  python SmogSense_Step11_Spike_Investigation.py "<path to SmogSenseData folder>"
The folder must contain embassyPM25/, CLARITYPM25/ and WEATHER/ (your raw OpenAQ + Open-Meteo CSVs).

Output: step11_events.csv (one row per suspicious event, with evidence + label) and step11_summary.txt.
All thresholds below are DEVELOPMENT choices: document them, do not tune them on the final test period.
"""
import sys, glob, os
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

ROOT = sys.argv[1] if len(sys.argv) > 1 else "SmogSenseData"
OUT = sys.argv[2] if len(sys.argv) > 2 else "."

# ---- development parameters ------------------------------------------------
FLAT_MIN_HOURS = 6      # identical hourly value for >= this many hours = flatline candidate
SPIKE_K = 5.0           # spike if value > rolling median(+-12h, excluding itself) + K * MAD
SPIKE_MIN_JUMP = 40     # and rises by at least this many ug/m3 vs previous hour
REVERT_HOURS = 3        # "reverts fast" if back near baseline within this many hours
HIGH_Q = 0.90           # candidate extreme = top 10% of the station's hours
# -----------------------------------------------------------------------------

def load_openaq(folder):
    files = glob.glob(os.path.join(ROOT, folder, "**", "*.csv"), recursive=True)
    df = pd.concat([pd.read_csv(f, usecols=["datetimeUtc", "value"]) for f in files])
    df["t"] = pd.to_datetime(df["datetimeUtc"], utc=True).dt.tz_convert("Asia/Karachi")
    df = df[df["value"] >= 0]
    s = df.set_index("t")["value"].sort_index().resample("1h").mean()
    return s[~s.index.duplicated()]

def load_weather():
    files = glob.glob(os.path.join(ROOT, "WEATHER", "*.csv"))
    w = pd.concat([pd.read_csv(f, skiprows=3) for f in files])
    w["t"] = pd.to_datetime(w["time"]).dt.tz_localize("Asia/Karachi", ambiguous="NaT", nonexistent="NaT")
    w = w.dropna(subset=["t"]).drop_duplicates("t").set_index("t").sort_index()
    return w.drop(columns=["time"])

def robust_base(s, win=25):
    """Rolling median and MAD over +-12h, excluding the centre hour."""
    arr = s.values
    med = np.full(len(arr), np.nan); mad = np.full(len(arr), np.nan)
    h = win // 2
    for i in range(h, len(arr) - h):
        w = np.concatenate([arr[i - h:i], arr[i + 1:i + h + 1]])
        w = w[~np.isnan(w)]
        if len(w) >= 12:
            m = np.median(w); med[i] = m; mad[i] = np.median(np.abs(w - m)) * 1.4826
    return pd.Series(med, s.index), pd.Series(np.maximum(mad, 5.0), s.index)

def weather_residual_z(pm, wx):
    """How far is PM2.5 from what weather + hour + month would expect? Out-of-fold by month blocks."""
    d = wx.join(pm.rename("pm"), how="inner").dropna()
    d["hour"] = d.index.hour; d["month"] = d.index.month
    X = d.drop(columns="pm"); y = d["pm"]
    groups = d.index.strftime("%Y-%m")
    pred = pd.Series(np.nan, d.index)
    for tr, te in GroupKFold(n_splits=5).split(X, y, groups):
        m = HistGradientBoostingRegressor(max_iter=150, random_state=0).fit(X.iloc[tr], y.iloc[tr])
        pred.iloc[te] = m.predict(X.iloc[te])
    res = y - pred
    mad = np.median(np.abs(res - res.median())) * 1.4826
    return (res / mad).rename("weather_z")

def find_events(pm, name):
    ev = []
    # flatlines
    run = (pm.diff() != 0).cumsum()
    for _, g in pm.dropna().groupby(run.reindex(pm.dropna().index)):
        if len(g) >= FLAT_MIN_HOURS:
            ev.append(dict(station=name, kind="flatline", start=g.index[0], end=g.index[-1], peak=g.iloc[0], hours=len(g)))
    # spikes
    med, mad = robust_base(pm)
    jump = pm.diff()
    cand = (pm > med + SPIKE_K * mad) & (jump >= SPIKE_MIN_JUMP)
    for t in pm.index[cand.fillna(False)]:
        nxt = pm.loc[t + pd.Timedelta(hours=1): t + pd.Timedelta(hours=REVERT_HOURS)]
        base = med.loc[t]
        reverts = bool((nxt <= base + 2 * mad.loc[t]).any())
        ev.append(dict(station=name, kind="spike", start=t, end=t, peak=pm.loc[t], hours=1, reverts_fast=reverts))
    return pd.DataFrame(ev)

def other_station_support(ev, other):
    """Does the other station also show elevated values around the event (+-2h)? NaN if no overlap."""
    omed, omad = robust_base(other)
    out = []
    for _, r in ev.iterrows():
        w = slice(r["start"] - pd.Timedelta(hours=3), r["end"] + pd.Timedelta(hours=3))
        ov = other.loc[w]
        if ov.notna().sum() < 3:
            out.append(np.nan); continue
        z = ((ov - omed.loc[w]) / omad.loc[w]).max()
        out.append(float(z))
    return pd.Series(out, index=ev.index)

def label(r):
    """v2: the second station is the only independent evidence. Weather residual is kept as information only
    (review showed it exceeds 3 for almost every sharp peak, so it cannot separate error from real)."""
    if r["kind"] == "flatline":
        return "likely_error_review", "frozen value; real PM2.5 rarely repeats exactly"
    fast = bool(r.get("reverts_fast"))
    if pd.isna(r["other_station_z"]):
        return "uncertain", "no second-station data; shape alone cannot separate error from real"
    if r["other_station_z"] >= 3:
        return "likely_real", "other station also elevated" + ("; jump reverses fast" if fast else "")
    if fast:
        return "likely_error", "jump reverses within hours; other station not elevated"
    return "uncertain", "stays elevated but other station not elevated"

def main():
    emb, cla, wx = load_openaq("embassyPM25"), load_openaq("CLARITYPM25"), load_weather()
    stations = {"embassy": (emb, cla), "clarity": (cla, emb)}
    allev = []
    for name, (pm, other) in stations.items():
        ev = find_events(pm, name)
        if ev.empty: continue
        wz = weather_residual_z(pm, wx)
        ev["weather_z"] = ev["start"].map(wz)
        ev["other_station_z"] = other_station_support(ev, other)
        hi = pm.quantile(HIGH_Q)
        ev["candidate_extreme"] = ev["peak"] >= hi
        ev["corr_48h"] = [other.loc[r.start - pd.Timedelta(hours=24): r.start + pd.Timedelta(hours=24)].corr(
            pm.loc[r.start - pd.Timedelta(hours=24): r.start + pd.Timedelta(hours=24)]) for r in ev.itertuples()]
        ev[["label", "reasons"]] = ev.apply(lambda r: pd.Series(label(r)), axis=1)
        ev["evidence_class"] = ev.label.map({"likely_real": "corroborated_event", "likely_error": "station_specific_anomaly",
                                              "likely_error_review": "station_specific_anomaly", "uncertain": "uncertain"})
        allev.append(ev)
    ev = pd.concat(allev, ignore_index=True)
    ev.to_csv(os.path.join(OUT, "step11_events.csv"), index=False)
    ov = emb.dropna().index.intersection(cla.dropna().index)
    lines = [f"Embassy hours: {emb.notna().sum()}  Clarity hours: {cla.notna().sum()}  overlap hours: {len(ov)}",
             f"Overlap period: {ov.min()} to {ov.max()}" if len(ov) else "No overlap",
             f"Hourly correlation in overlap: {emb.loc[ov].corr(cla.loc[ov]):.3f}" if len(ov) else "",
             "", "Events by station/kind/label:", ev.groupby(["station", "kind", "label"]).size().to_string(),
             "", "Candidate extremes labelled likely_error (check these by hand):",
             str(((ev.candidate_extreme) & (ev.label.str.contains("error"))).sum())]
    open(os.path.join(OUT, "step11_summary.txt"), "w").write("\n".join(lines))
    print("\n".join(lines))

if __name__ == "__main__":
    main()
