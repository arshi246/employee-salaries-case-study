"""SF Salaries - portfolio case study (Streamlit, single page).

Run locally (the bundled .streamlit/config.toml already binds to 127.0.0.1):

    streamlit run app.py

Published by the author: code at https://github.com/arshi246/employee-salaries-case-study
with a hosted demo on Streamlit Community Cloud. The raw dataset is never
bundled; local runs bind to 127.0.0.1 via .streamlit/config.toml.

Performance model:
- The first screen (hero, summary, reviewed benchmark, data-quality facts,
  methodology, footer) renders from fixed reviewed constants with NO CSV read.
- The development-data detail sections and the prediction demo load only after
  an explicit user action. Both share ONE cached artifact build (one CSV read),
  keyed by the file's size and modification time so stale caches are not
  silently reused. The raw/development DataFrame itself is never cached.
- The Fold 2 parity check is a separately labelled local validation step,
  hidden unless the app is started with the environment variable
  SF_PARITY_CHECK=1; it runs once per session on an explicit click.

Data access (fail-closed two-pass loader, unchanged policy):
- Pass 1 reads only the Year column to build a row map. The file's raw bytes
  are necessarily scanned and pass 1 reads Year values for all rows; the whole
  CSV is NOT claimed to be unscanned.
- Pass 2 keeps the header, skips every data line outside 2011-2013 at parse
  time, and reads only allowlisted columns (never EmployeeName or Id). 2014
  pay rows are never materialized in the parsed development DataFrame, and no
  new 2014 pay statistic is computed or displayed.
- If the physical line layout, record count, or exact development year counts
  do not match expectations, the app shows a safe error and stops. There is no
  fallback that parses 2014 pay values.

Honesty notes: responsive behavior at 360/768/1280 px, contrast ratios, and
demo/notebook parity are design targets; none is claimed as verified until
actually checked. Nothing here is an observed salary or HR advice.
"""

import json
import os
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ----------------------------- Configuration -------------------------------

RAW_DATA_PATH = Path("Salaries.csv")
ASSETS_DIR = Path("assets")                   # bundled privacy-safe aggregates (hosted demo)
ASSETS_AGG = ASSETS_DIR / "aggregates.json"
ASSETS_MODEL = ASSETS_DIR / "m1_model.joblib"
ALLOWED_COLUMNS = ["Year", "JobTitle", "BasePay", "OvertimePay", "OtherPay", "Benefits"]

DEV_YEARS = [2011, 2012, 2013]
DEMO_TRAIN_YEARS = [2011, 2012]
DEMO_HYPOTHETICAL_YEAR = 2013
PAY_COLUMNS = ["BasePay", "OvertimePay", "OtherPay", "Benefits"]

EXPECTED_TOTAL_RECORDS = 148_654
EXPECTED_DEV_COUNTS = {2011: 36_159, 2012: 36_766, 2013: 37_606}
EXPECTED_DEV_TOTAL = 110_531

MIN_GROUP_DISPLAY = 100
MIN_BIN_COUNT = 100
HIST_INITIAL_BINS = 50
IQR_K_PRIMARY = 1.5
IQR_K_FAR_OUT = 3.0
TOP_TITLES_DISPLAY = 15
RIDGE_ALPHA = 1.0

CASING_PAIRS = [
    ("Transit Operator", "TRANSIT OPERATOR"),
    ("Special Nurse", "SPECIAL NURSE"),
    ("Registered Nurse", "REGISTERED NURSE"),
]

# Palette (kept in sync with .streamlit/config.toml)
INK = "#0F172A"
SLATE = "#475569"
MUTED = "#64748B"
LINE = "#E6E8F0"
BG = "#F6F7FB"
INDIGO = "#4F46E5"
VIOLET = "#7C3AED"
PINK = "#DB2777"
TEAL = "#0D9488"
AMBER = "#B45309"
GRAY = "#94A3B8"

REVIEWED_FOLD2 = {"B1_MAE": 15_600, "M1_MAE": 17_700, "B1_RMSE": 25_000, "M1_RMSE": 24_700}

# Reviewed MAE/RMSE values (fixed; the 2014 result is never recomputed).
BENCH_MAE = {
    "Fold 1 (2011 -> 2012)": {"B0": 33_200, "B1": 23_000, "M1": 24_400},
    "Fold 2 (2011-12 -> 2013)": {"B0": 35_300, "B1": 15_600, "M1": 17_700},
    "2014 (exploratory)": {"B0": 35_100, "B1": 15_800, "M1": 16_700},
}
BENCH_RMSE = pd.DataFrame(
    [
        {"Evaluation": "Fold 1 (2011 -> 2012)", "B0": "$41,900", "B1": "$34,500", "M1": "$33,400"},
        {"Evaluation": "Fold 2 (2011-12 -> 2013)", "B0": "$44,600", "B1": "$25,000", "M1": "$24,700"},
        {"Evaluation": "2014 (exploratory)", "B0": "$44,100", "B1": "$26,800", "M1": "$26,500"},
    ]
).set_index("Evaluation")

T1_ARITHMETIC = pd.DataFrame(
    [
        {"Equation": "TotalPay = BasePay + OvertimePay + OtherPay",
         "Eligible rows": "109,926", "Matches within $0.01": "109,926 (100.00%)",
         "Excluded (missing)": "605"},
        {"Equation": "TotalPayBenefits = TotalPay + Benefits",
         "Eligible rows": "74,372", "Matches within $0.01": "74,372 (100.00%)",
         "Excluded (missing)": "36,159"},
    ]
).set_index("Equation")

# Record counts per year, used only for the decorative mini-chart in the KPI card.
# 2011-2013 come from the expected development counts; 2014 is the reviewed
# total (148,654 - 110,531). No 2014 pay statistic is involved.
YEAR_RECORD_COUNTS = [
    EXPECTED_DEV_COUNTS[2011],
    EXPECTED_DEV_COUNTS[2012],
    EXPECTED_DEV_COUNTS[2013],
    EXPECTED_TOTAL_RECORDS - EXPECTED_DEV_TOTAL,
]

EXPLORATORY_2014_BANNER = (
    "<strong>2014 is an exploratory temporal evaluation with disclosed prior "
    "exposure - not an untouched holdout or a prospective prediction.</strong> "
    "2014 pay distributions were never profiled; 2014 BasePay labels were used "
    "once, in the previously approved single frozen evaluation (4 records "
    "excluded for unavailable/unparseable BasePay). This app performs no new "
    "2014 computations and never parses 2014 pay rows into its development data."
)


def round_100(x):
    return int(round(float(x) / 100.0) * 100)


def normalize_titles(series):
    return series.str.strip().str.casefold()


def file_signature():
    """Cache key component: (size, mtime) of the CSV, so cached artifacts are
    not silently reused if the file changes."""
    stat = RAW_DATA_PATH.stat()
    return int(stat.st_size), int(stat.st_mtime)


# ----------------------- Fail-closed two-pass loader ------------------------


def _load_dev_frame():
    """Returns (dev_frame, None) or (None, error). Never cached by design."""
    if not RAW_DATA_PATH.exists():
        return None, (
            f"'{RAW_DATA_PATH}' was not found next to app.py. Download it from the "
            "Kaggle 'SF Salaries' dataset page (login required) and place it, "
            "unchanged, in the project root."
        )
    with open(RAW_DATA_PATH, "rb") as fh:
        physical_lines = sum(1 for _ in fh)
    try:
        years = pd.read_csv(RAW_DATA_PATH, usecols=["Year"], low_memory=False)["Year"]
    except ValueError as exc:
        return None, f"Fail-closed: the Year column could not be read ({exc})."
    n_records = len(years)
    if n_records != EXPECTED_TOTAL_RECORDS:
        return None, (f"Fail-closed: expected {EXPECTED_TOTAL_RECORDS:,} data records, "
                      f"found {n_records:,}. Stopping; no fallback is attempted.")
    if physical_lines != n_records + 1:
        return None, (
            f"Fail-closed: {physical_lines:,} physical lines vs {n_records:,} records "
            "+ 1 header. The line layout is ambiguous (possible embedded newlines), "
            "so the skiprows row mapping cannot be trusted. Stopping; no fallback."
        )
    keep_rows = set(years.index[years.isin(DEV_YEARS)])
    del years
    if len(keep_rows) != EXPECTED_DEV_TOTAL:
        return None, (f"Fail-closed: pass 1 found {len(keep_rows):,} development rows, "
                      f"expected {EXPECTED_DEV_TOTAL:,}. Stopping; no fallback.")

    def _skip(line_idx):
        return line_idx != 0 and (line_idx - 1) not in keep_rows

    try:
        dev = pd.read_csv(RAW_DATA_PATH, usecols=ALLOWED_COLUMNS, skiprows=_skip,
                          low_memory=False)
    except ValueError as exc:
        return None, f"Fail-closed: allowlisted columns could not be read ({exc})."
    counts = dev["Year"].value_counts().to_dict()
    if len(dev) != EXPECTED_DEV_TOTAL or counts != EXPECTED_DEV_COUNTS:
        return None, (
            "Fail-closed: second-pass year counts do not exactly match the expected "
            f"development counts {EXPECTED_DEV_COUNTS} (got {counts}, total "
            f"{len(dev):,}). Stopping; no fallback that parses 2014 pay values."
        )
    return dev, None


# ----------------- One read -> all session artifacts (cached) ---------------


@st.cache_resource(show_spinner=False)
def build_session_artifacts(file_size: int, file_mtime: int):
    """Single CSV read producing BOTH the detail-section aggregates and the
    fitted demo systems. Cached per (size, mtime); the raw/development
    DataFrame stays local to this function and is never cached."""
    dev, err = _load_dev_frame()
    if err:
        return {"error": err}
    n_dev = len(dev)
    pay_numeric = {c: pd.to_numeric(dev[c], errors="coerce") for c in PAY_COLUMNS}
    art = {"n_dev": n_dev}

    # Summary statistics (approved P1 logic; no min/max/mode displayed).
    stat_rows = []
    for col, s in pay_numeric.items():
        v = s.dropna()
        stat_rows.append({
            "column": col,
            "non_missing": f"{int(s.notna().sum()):,}",
            "missing": f"{int(s.isna().sum()):,}",
            "missing_%": round(s.isna().mean() * 100, 2),
            "mean_$": round_100(v.mean()),
            "median_$": round_100(v.median()),
            "std_$": round_100(v.std()),
            "Q1_$": round_100(v.quantile(0.25)),
            "Q3_$": round_100(v.quantile(0.75)),
            "skew": round(v.skew(), 2),
        })
    art["stats"] = pd.DataFrame(stat_rows).set_index("column")

    # Sign summary (approved P1 logic).
    sign_rows = []
    for col, s in pay_numeric.items():
        v = s.dropna()
        sign_rows.append({
            "column": col,
            "negative": f"{int((v < 0).sum()):,}",
            "zero": f"{int((v == 0).sum()):,} ({(v == 0).mean() * 100:.1f}%)",
            "positive": f"{int((v > 0).sum()):,}",
            "denominator (non-missing)": f"{len(v):,}",
        })
    art["signs"] = pd.DataFrame(sign_rows).set_index("column")

    # IQR flags (approved P1 logic; descriptive only).
    iqr_rows = []
    for col, s in pay_numeric.items():
        v = s.dropna()
        if len(v) < 30:
            continue
        q1, q3 = v.quantile(0.25), v.quantile(0.75)
        iqr = q3 - q1
        if iqr == 0:
            continue
        lo, hi = q1 - IQR_K_PRIMARY * iqr, q3 + IQR_K_PRIMARY * iqr
        kept = v[(v >= lo) & (v <= hi)]
        iqr_rows.append({
            "column": col,
            "fence_high_$": round_100(hi),
            "flagged_above": f"{int((v > hi).sum()):,} ({(v > hi).mean() * 100:.2f}%)",
            "far_out_k3": f"{int((v > q3 + IQR_K_FAR_OUT * iqr).sum()):,}",
            "mean_all_$": round_100(v.mean()),
            "mean_excl_$": round_100(kept.mean()),
            "median_all_$": round_100(v.median()),
            "median_excl_$": round_100(kept.median()),
        })
    art["iqr"] = pd.DataFrame(iqr_rows).set_index("column")

    # Privacy-aware histograms (approved C-P1 logic).
    histograms = {}
    for col, s in pay_numeric.items():
        v = s.dropna().to_numpy()
        if v.size < MIN_BIN_COUNT:
            continue
        lo_e = np.floor(v.min() / 100.0) * 100
        hi_e = np.ceil(v.max() / 100.0) * 100
        if hi_e <= lo_e:
            continue
        counts, edges = np.histogram(v, bins=np.linspace(lo_e, hi_e, HIST_INITIAL_BINS + 1))
        m_counts, m_edges, acc = [], [edges[0]], 0
        for c, right in zip(counts, edges[1:]):
            acc += int(c)
            if acc >= MIN_BIN_COUNT:
                m_counts.append(acc)
                m_edges.append(right)
                acc = 0
        if acc > 0 and m_counts:
            m_counts[-1] += acc
            m_edges[-1] = edges[-1]
        if m_counts and min(m_counts) >= MIN_BIN_COUNT:
            histograms[col] = {"edges": m_edges, "counts": m_counts, "n": int(v.size)}
    art["histograms"] = histograms

    # BasePay by year (approved P2.3 logic) + aggregate box stats.
    bp = pay_numeric["BasePay"]
    year_rows, bxp_stats = [], []
    for year in DEV_YEARS:
        mask = dev["Year"] == year
        total = int(mask.sum())
        v = bp[mask].dropna()
        year_rows.append({
            "Year": year, "records": f"{total:,}", "valid_BasePay": f"{len(v):,}",
            "missing": f"{total - len(v):,}",
            "mean_$": round_100(v.mean()), "median_$": round_100(v.median()),
        })
        q1, med, q3 = v.quantile(0.25), v.median(), v.quantile(0.75)
        iqr = q3 - q1
        bxp_stats.append({
            "Year": int(year), "n": int(len(v)),
            "whislo": round_100(v[v >= q1 - 1.5 * iqr].min()),
            "q1": round_100(q1), "med": round_100(med), "q3": round_100(q3),
            "whishi": round_100(v[v <= q3 + 1.5 * iqr].max()),
        })
    art["by_year"] = pd.DataFrame(year_rows).set_index("Year")
    art["box_df"] = pd.DataFrame(bxp_stats)  # display values rounded to $100

    # Top titles (approved P2.4 logic; labels exactly as stored).
    frame = pd.DataFrame({"JobTitle": dev["JobTitle"], "BasePay_num": bp})
    records_per_title = frame.groupby("JobTitle").size()
    valid_groups = frame.dropna(subset=["BasePay_num"]).groupby("JobTitle")["BasePay_num"]
    valid_counts = valid_groups.size()
    top = valid_counts[valid_counts >= MIN_GROUP_DISPLAY].sort_values(ascending=False).head(TOP_TITLES_DISPLAY)
    title_rows = []
    for title in top.index:
        v = valid_groups.get_group(title)
        title_rows.append({
            "JobTitle": title,
            "records": f"{int(records_per_title.get(title, 0)):,}",
            "valid_BasePay": f"{len(v):,}",
            "mean_$": round_100(v.mean()),
            "median_$": round_100(v.median()),
        })
    art["top_titles"] = pd.DataFrame(title_rows).set_index("JobTitle")
    art["suppressed_titles"] = int((valid_counts < MIN_GROUP_DISPLAY).sum())

    # Casing diagnostic (approved Section 11 scope).
    casing_rows = []
    for a, b in CASING_PAIRS:
        for label in (a, b):
            counts = dev.loc[dev["JobTitle"] == label, "Year"].value_counts()
            row = {"stored label": label}
            for year in DEV_YEARS:
                c = int(counts.get(year, 0))
                row[str(year)] = f"{c:,}" if c >= MIN_GROUP_DISPLAY else f"<{MIN_GROUP_DISPLAY} (suppressed)"
            casing_rows.append(row)
    art["casing"] = pd.DataFrame(casing_rows).set_index("stored label")

    # Demo systems: Fold 2 training only (2011-2012, valid labels, never imputed).
    train = dev[dev["Year"].isin(DEMO_TRAIN_YEARS)].copy()
    del dev
    train["BasePay_num"] = pd.to_numeric(train["BasePay"], errors="coerce")
    train = train.dropna(subset=["BasePay_num"])
    train["title_norm"] = normalize_titles(train["JobTitle"])
    medians_all = train.groupby("title_norm")["BasePay_num"].median()
    support = train.groupby("title_norm").size()
    preprocessor = ColumnTransformer(transformers=[
        ("title", OneHotEncoder(handle_unknown="ignore"), ["title_norm"]),
        ("year", StandardScaler(), ["Year"]),
    ])
    m1 = Pipeline(steps=[("preprocess", preprocessor), ("ridge", Ridge(alpha=RIDGE_ALPHA))])
    m1.fit(train[["title_norm", "Year"]], train["BasePay_num"])
    art["demo"] = {
        "eligible_titles": sorted(support[support >= MIN_GROUP_DISPLAY].index.tolist()),
        "medians_all": medians_all,            # internal; never displayed in full
        "support": support,
        "global_median": float(train["BasePay_num"].median()),
        "m1": m1,
        "n_train": len(train),
    }
    return art



@st.cache_resource(show_spinner=False)
def load_bundled_artifacts():
    """Hosted-demo mode: reconstruct the reviewed privacy-safe aggregates and
    the frozen demo systems from bundled assets. No raw data is involved -
    assets are generated locally by export_demo_assets.py and contain only
    aggregate tables, histogram bin counts, $100-rounded per-title medians
    (>= 100 training records each), and fitted model coefficients."""
    try:
        payload = json.loads(ASSETS_AGG.read_text())
    except Exception as exc:
        return {"error": f"Bundled aggregates could not be read ({exc})."}

    def as_df(key, index_col):
        return pd.DataFrame(payload[key]).set_index(index_col)

    art = {
        "n_dev": payload["n_dev"],
        "stats": as_df("stats", "column"),
        "signs": as_df("signs", "column"),
        "iqr": as_df("iqr", "column"),
        "histograms": payload["histograms"],
        "by_year": as_df("by_year", "Year"),
        "box_df": pd.DataFrame(payload["box_df"]),
        "top_titles": as_df("top_titles", "JobTitle"),
        "suppressed_titles": payload["suppressed_titles"],
        "casing": as_df("casing", "stored label"),
        "source": "bundled",
    }
    try:
        import joblib
        m1 = joblib.load(ASSETS_MODEL)
    except Exception as exc:
        return {"error": f"Bundled demo model could not be loaded ({exc})."}
    d = payload["demo"]
    art["demo"] = {
        "eligible_titles": d["eligible_titles"],
        "medians_all": d["medians"],
        "support": d["support"],
        "m1": m1,
        "n_train": d["n_train"],
    }
    return art


def get_artifacts():
    """Prefer the live local CSV (fail-closed loader); otherwise fall back to
    the bundled privacy-safe assets used by the hosted demo."""
    if RAW_DATA_PATH.exists():
        art = build_session_artifacts(*file_signature())
        if "error" not in art:
            art["source"] = "live"
        return art
    if ASSETS_AGG.exists() and ASSETS_MODEL.exists():
        return load_bundled_artifacts()
    return {"error": (
        "Neither the local Kaggle 'Salaries.csv' nor the bundled 'assets/' files "
        "were found. See the GitHub README for setup steps."
    )}


def run_parity_check(file_size: int, file_mtime: int):
    """Local validation step (owner-only): scores the demo-built systems on the
    2013 development validation records and compares rounded aggregates with
    the reviewed Fold 2 metrics. Never accesses 2014; never tunes."""
    art = build_session_artifacts(file_size, file_mtime)
    if "error" in art:
        return {"error": art["error"]}
    dev, err = _load_dev_frame()
    if err:
        return {"error": err}
    val = dev[dev["Year"] == 2013].copy()
    del dev
    val["BasePay_num"] = pd.to_numeric(val["BasePay"], errors="coerce")
    val = val.dropna(subset=["BasePay_num"])
    val["title_norm"] = normalize_titles(val["JobTitle"])
    y = val["BasePay_num"].to_numpy()
    demo = art["demo"]
    b1 = val["title_norm"].map(demo["medians_all"]).fillna(demo["global_median"]).to_numpy()
    m1 = demo["m1"].predict(val[["title_norm", "Year"]])
    computed = {
        "B1_MAE": round_100(np.mean(np.abs(y - b1))),
        "M1_MAE": round_100(np.mean(np.abs(y - m1))),
        "B1_RMSE": round_100(np.sqrt(np.mean((y - b1) ** 2))),
        "M1_RMSE": round_100(np.sqrt(np.mean((y - m1) ** 2))),
    }
    return {"computed": computed, "reviewed": REVIEWED_FOLD2, "val_n": len(val)}


# --------------------------------- Styling ----------------------------------

st.set_page_config(page_title="SF Salaries - Median Baseline vs ML", page_icon="📊",
                   layout="wide")

CSS_VARS = f"""
:root {{
  --ink: {INK}; --slate: {SLATE}; --muted: {MUTED}; --line: {LINE}; --bg: {BG};
  --indigo: {INDIGO}; --violet: {VIOLET}; --pink: {PINK}; --teal: {TEAL};
  --amber: {AMBER}; --gray: {GRAY};
}}
"""

CSS = """
html { scroll-behavior: smooth; }
.stApp {
  background:
    radial-gradient(900px 420px at 92% -8%, rgba(124,58,237,0.10), transparent 60%),
    radial-gradient(800px 380px at -5% 12%, rgba(13,148,136,0.08), transparent 60%),
    var(--bg);
  font-family: Inter, "Segoe UI", system-ui, -apple-system, Roboto, "Helvetica Neue", Arial, sans-serif;
}
[data-testid="stHeader"] { background: transparent; }
[data-testid="stToolbar"], #MainMenu, footer { visibility: hidden; }
.block-container { max-width: 1120px; padding-top: 1.6rem; padding-bottom: 3rem; }

/* ---------- Typography ---------- */
.stApp h2 {
  color: var(--ink); font-weight: 800; letter-spacing: -0.02em;
  font-size: 1.85rem; margin-top: 0.1rem; padding-top: 0.2rem;
}
.stApp h3 { color: var(--ink); font-weight: 700; letter-spacing: -0.01em; }
.stApp p, .stApp li { color: var(--slate); line-height: 1.65; }
.stApp strong { color: var(--ink); }
.eyebrow {
  display: inline-flex; align-items: center; gap: 0.5rem; margin-top: 2.6rem;
  font-size: 0.74rem; font-weight: 700; letter-spacing: 0.14em; text-transform: uppercase;
  color: var(--indigo);
}
.eyebrow::before {
  content: ""; width: 22px; height: 3px; border-radius: 3px;
  background: linear-gradient(90deg, var(--indigo), var(--pink));
}

/* ---------- Hero (soft palette; tall, not wide) ---------- */
.hero {
  position: relative; overflow: hidden; border-radius: 28px;
  max-width: 1120px; margin: 0 auto; padding: 2.4rem 2.8rem 2.2rem;
  background:
    radial-gradient(520px 320px at 88% 10%, rgba(255,255,255,0.12), transparent 62%),
    radial-gradient(460px 300px at 8% 108%, rgba(253,224,71,0.10), transparent 60%),
    linear-gradient(150deg, #3B4371 0%, #4C4F8C 55%, #7A5C99 100%);
  box-shadow: 0 34px 80px -30px rgba(122,92,153,0.55), 0 10px 30px -18px rgba(59,67,113,0.5);
}
.hero::after {
  content: ""; position: absolute; inset: 0; pointer-events: none; opacity: 0.12;
  background-image: radial-gradient(rgba(255,255,255,0.9) 1px, transparent 1px);
  background-size: 22px 22px;
  -webkit-mask-image: linear-gradient(120deg, transparent 30%, #000 100%);
          mask-image: linear-gradient(120deg, transparent 30%, #000 100%);
}
.hero-grid {
  position: relative; z-index: 1; display: grid; gap: 1.8rem; align-items: center;
  grid-template-columns: 1fr;
}
@media (max-width: 640px) { .hero { padding: 2.0rem 1.3rem; } }
.hero-pill {
  display: inline-flex; align-items: center; gap: 0.5rem; padding: 0.35rem 0.85rem;
  border-radius: 999px; font-size: 0.78rem; font-weight: 600; letter-spacing: 0.02em;
  background: rgba(255,255,255,0.14); border: 1px solid rgba(255,255,255,0.30);
  color: #FFFFFF; backdrop-filter: blur(6px);
}
.hero-pill .dot {
  width: 8px; height: 8px; border-radius: 50%; background: #FDE68A;
  box-shadow: 0 0 0 4px rgba(253,230,138,0.20);
}
.stApp .hero h1 {
  color: #FFFFFF !important; font-weight: 850 !important; letter-spacing: -0.035em !important;
  font-size: 2.9rem !important; line-height: 1.06 !important; margin: 1rem 0 0.9rem 0 !important;
  padding: 0 !important;
}
@media (max-width: 640px) { .stApp .hero h1 { font-size: 2.15rem !important; } }
.hero h1 .hl {
  background: linear-gradient(90deg, #FFE9A8, #FFC98A);
  -webkit-background-clip: text; background-clip: text; color: transparent;
  -webkit-text-fill-color: transparent;
}
.stApp .hero .sub { color: rgba(255,255,255,0.90); font-size: 1.04rem; max-width: 44rem; margin: 0 0 1.0rem 0; }
.hero-badges { display: flex; flex-wrap: wrap; gap: 0.4rem; margin-bottom: 1.0rem; }
.badge {
  padding: 0.22rem 0.7rem; border-radius: 8px; font-size: 0.76rem; font-weight: 600;
  background: rgba(15,23,42,0.24); color: #FFFFFF; border: 1px solid rgba(255,255,255,0.20);
}
.verdict {
  display: inline-flex; align-items: center; gap: 0.6rem; padding: 0.6rem 1.1rem;
  border-radius: 12px; background: #FFFFFF; color: var(--ink); font-weight: 750;
  font-size: 0.98rem; box-shadow: 0 12px 28px -10px rgba(15,23,42,0.5);
}
.verdict .tick {
  display: inline-flex; width: 22px; height: 22px; border-radius: 50%; align-items: center;
  justify-content: center; background: #10B981; color: #fff; font-size: 0.8rem;
}

/* Hero scoreboard */
.board {
  border-radius: 20px; padding: 1.25rem 1.3rem 1.1rem; color: #fff;
  background: rgba(255,255,255,0.12); border: 1px solid rgba(255,255,255,0.28);
  backdrop-filter: blur(14px); box-shadow: 0 20px 40px -20px rgba(15,23,42,0.5);
}
.board-head { display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 0.9rem; }
.board-title { font-weight: 700; font-size: 0.95rem; color: #fff; }
.board-note { font-size: 0.72rem; color: rgba(255,255,255,0.8); letter-spacing: 0.04em; text-transform: uppercase; }
.brow { margin-bottom: 0.85rem; }
.brow-top { display: flex; justify-content: space-between; font-size: 0.82rem; margin-bottom: 0.3rem; color: #fff; }
.brow-top b { color: #fff; font-weight: 750; }
.track { height: 12px; border-radius: 999px; background: rgba(255,255,255,0.18); overflow: hidden; }
.fill { height: 100%; border-radius: 999px; }
.win-tag {
  margin-left: 0.4rem; padding: 0.05rem 0.45rem; border-radius: 6px; font-size: 0.66rem;
  font-weight: 800; letter-spacing: 0.06em; background: #FDE047; color: #422006;
}
.board-foot { font-size: 0.74rem; color: rgba(255,255,255,0.85); margin-top: 0.2rem; }

/* Standalone Fold 2 scoreboard (shown below the hero, in its own card) */
.board-card {
  position: relative; max-width: 1120px; margin: 1.3rem auto 0; background: #FFFFFF;
  border: 1px solid var(--line); border-radius: 20px; padding: 1.45rem 1.45rem 1.15rem;
  box-shadow: 0 20px 48px -22px rgba(79,70,229,0.38); overflow: hidden;
}
.board-card::before {
  content: ""; position: absolute; left: 0; right: 0; top: 0; height: 5px;
  background: linear-gradient(90deg, #F59E0B, #FBBF24, #8B5CF6);
}
.bc-head { display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 0.95rem; gap: 0.6rem; flex-wrap: wrap; }
.bc-title { font-weight: 800; font-size: 1.05rem; color: var(--ink); }
.bc-note { font-size: 0.72rem; color: var(--muted); letter-spacing: 0.06em; text-transform: uppercase; font-weight: 700; }
.board-card .brow-top { color: var(--ink); }
.board-card .brow-top b { color: var(--ink); }
.board-card .track { background: #EEF0F8; }
.bc-foot { font-size: 0.8rem; color: var(--muted); margin-top: 0.25rem; }

/* ---------- Nav ---------- */
.nav { display: flex; flex-wrap: wrap; gap: 0.45rem; margin: 1.1rem 0 0.4rem 0; }
.nav a {
  padding: 0.42rem 0.95rem; border-radius: 999px; background: #FFFFFF; color: var(--ink) !important;
  font-size: 0.86rem; font-weight: 600; text-decoration: none !important;
  border: 1px solid var(--line); transition: all .18s ease;
}
.nav a:hover { background: var(--indigo); color: #FFFFFF !important; border-color: var(--indigo);
  transform: translateY(-1px); box-shadow: 0 8px 18px -8px rgba(79,70,229,0.6); }
.disclaimer { color: var(--muted); font-size: 0.82rem; margin: 0.6rem 0 0 0; }

/* ---------- KPI cards ---------- */
.kpi-grid { display: grid; gap: 14px; grid-template-columns: repeat(auto-fit, minmax(235px, 1fr)); margin: 0.9rem 0 1.1rem 0; }
.kpi {
  position: relative; overflow: hidden; background: #FFFFFF; border: 1px solid var(--line);
  border-radius: 20px; padding: 1.1rem 1.2rem 1.05rem;
  box-shadow: 0 1px 2px rgba(15,23,42,0.04), 0 14px 30px -18px rgba(79,70,229,0.30);
  transition: transform .2s ease, box-shadow .2s ease;
}
.kpi:hover { transform: translateY(-4px); box-shadow: 0 1px 2px rgba(15,23,42,0.04), 0 22px 40px -18px rgba(79,70,229,0.45); }
.kpi::before { content: ""; position: absolute; left: 0; right: 0; top: 0; height: 4px; background: var(--accent); }
.kpi::after {
  content: ""; position: absolute; right: -40px; top: -40px; width: 130px; height: 130px; border-radius: 50%;
  background: var(--accent); opacity: 0.07;
}
.kpi-top { display: flex; align-items: center; gap: 0.6rem; }
.kpi-ico {
  width: 36px; height: 36px; border-radius: 11px; display: inline-flex; align-items: center; justify-content: center;
  background: color-mix(in srgb, var(--accent) 12%, white); color: var(--accent);
}
.kpi-ico svg { width: 19px; height: 19px; fill: none; stroke: currentColor; stroke-width: 2; stroke-linecap: round; stroke-linejoin: round; }
.kpi-label { font-size: 0.76rem; font-weight: 700; letter-spacing: 0.06em; text-transform: uppercase; color: var(--muted); }
.kpi-val { font-size: 2.3rem; font-weight: 850; letter-spacing: -0.03em; color: var(--ink); margin: 0.75rem 0 0.35rem; line-height: 1; }
.kpi-foot { display: flex; align-items: center; justify-content: space-between; gap: 0.5rem; min-height: 34px; }
.pill {
  display: inline-flex; align-items: center; gap: 0.25rem; padding: 0.2rem 0.6rem; border-radius: 999px;
  font-size: 0.76rem; font-weight: 750; white-space: nowrap;
}
.pill.good { background: #DCFCE7; color: #166534; }
.pill.info { background: #E0E7FF; color: #3730A3; }
.pill.warn { background: #FEF3C7; color: #92400E; }
.kpi-sub { font-size: 0.78rem; color: var(--muted); margin-top: 0.55rem; }
.kpi svg.spark { flex-shrink: 0; }

/* ---------- Verdict cards ---------- */
.vgrid { display: grid; gap: 14px; grid-template-columns: repeat(auto-fit, minmax(235px, 1fr)); margin: 0.6rem 0 1rem; }
.vcard { background: #fff; border: 1px solid var(--line); border-radius: 16px; padding: 0.95rem 1.1rem; }
.vcard .t { font-size: 0.78rem; font-weight: 700; color: var(--muted); letter-spacing: 0.04em; text-transform: uppercase; }
.vcard .d { font-size: 1.5rem; font-weight: 850; color: var(--indigo); letter-spacing: -0.02em; margin: 0.3rem 0 0.1rem; }
.vcard .s { font-size: 0.82rem; color: var(--slate); }

/* ---------- Generic cards ---------- */
.fgrid { display: grid; gap: 14px; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); margin: 0.8rem 0 1rem; }
.fcard { background: #fff; border: 1px solid var(--line); border-radius: 18px; padding: 1.15rem 1.2rem;
  box-shadow: 0 14px 30px -22px rgba(15,23,42,0.35); }
.fcard .n { display: inline-flex; width: 34px; height: 34px; border-radius: 10px; align-items: center; justify-content: center;
  font-weight: 800; color: #fff; background: linear-gradient(135deg, var(--indigo), var(--violet)); margin-bottom: 0.7rem; }
.fcard h4 { margin: 0 0 0.35rem 0; font-size: 1.02rem; color: var(--ink); font-weight: 750; }
.fcard p { margin: 0; font-size: 0.9rem; color: var(--slate); }

.steps { display: grid; gap: 12px; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); margin: 0.8rem 0 1rem; }
.step { position: relative; background: #fff; border: 1px solid var(--line); border-radius: 16px; padding: 1rem 1.05rem; }
.step .i { font-size: 0.72rem; font-weight: 800; letter-spacing: 0.12em; color: var(--pink); }
.step h5 { margin: 0.25rem 0 0.2rem; font-size: 0.98rem; color: var(--ink); font-weight: 750; }
.step p { margin: 0; font-size: 0.84rem; }

/* ---------- Caveat ---------- */
.caveat {
  display: flex; gap: 0.75rem; align-items: flex-start; background: #FFFBEB; border: 1px solid #FDE68A;
  border-left: 5px solid #F59E0B; padding: 0.9rem 1.1rem; border-radius: 14px;
  color: #451A03; font-size: 0.9rem; margin: 0.8rem 0; line-height: 1.55;
}
.caveat .ic { font-size: 1.1rem; line-height: 1.4; }
.caveat strong { color: #451A03; }

/* ---------- Demo compare ---------- */
.cmp { background: #fff; border: 1px solid var(--line); border-radius: 20px; padding: 1.2rem 1.3rem; margin: 0.8rem 0;
  box-shadow: 0 14px 30px -22px rgba(79,70,229,0.4); }
.cmp-row { margin-bottom: 1rem; }
.cmp-top { display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 0.35rem; }
.cmp-name { font-weight: 700; color: var(--ink); font-size: 0.95rem; }
.cmp-name small { color: var(--muted); font-weight: 600; margin-left: 0.4rem; }
.cmp-val { font-size: 1.55rem; font-weight: 850; letter-spacing: -0.02em; color: var(--ink); }
.cmp .track { background: #EEF0F8; height: 14px; }
.cmp-gap { display: flex; flex-wrap: wrap; gap: 0.5rem; align-items: center; font-size: 0.86rem; color: var(--slate); }

/* ---------- Streamlit widgets ---------- */
.stButton > button {
  border-radius: 12px; font-weight: 700; padding: 0.55rem 1.3rem; border: 1px solid var(--line);
  transition: all .18s ease;
}
.stButton > button[kind="primary"] {
  background: linear-gradient(120deg, var(--indigo), var(--violet)); border: none;
  color: #FFFFFF !important; box-shadow: 0 12px 24px -12px rgba(79,70,229,0.7);
}
.stButton > button[kind="primary"] p, .stButton > button[kind="primary"] span,
.stButton > button[kind="primary"] div { color: #FFFFFF !important; }
.stButton > button[kind="primary"]:hover { transform: translateY(-2px); filter: brightness(1.06); }
[data-testid="stExpander"] { border: 1px solid var(--line) !important; border-radius: 14px !important; background: #fff; overflow: hidden; }
[data-testid="stExpander"] summary {
  font-weight: 700;
  background: linear-gradient(90deg, #EEF0FB 0%, #FFFFFF 70%);
  border-left: 4px solid var(--indigo);
}
[data-testid="stExpander"] summary p, [data-testid="stExpander"] summary span {
  color: var(--indigo) !important; font-weight: 700 !important;
}
[data-testid="stExpander"] summary:hover p, [data-testid="stExpander"] summary:hover span {
  color: var(--violet) !important;
}
[data-testid="stExpander"] summary svg { fill: var(--indigo); color: var(--indigo); }
button[data-baseweb="tab"] { font-weight: 650; }
[data-testid="stDataFrame"] { border: 1px solid var(--line); border-radius: 12px; overflow: hidden; }
[data-testid="stImage"] img, [data-testid="stPyplot"] img { border-radius: 14px; }

/* ---------- Footer ---------- */
.footer {
  margin-top: 3rem; padding: 1.4rem 1.5rem; border-radius: 20px; background: #fff; border: 1px solid var(--line);
  color: var(--slate); font-size: 0.88rem; line-height: 1.8;
}
.footer a { color: var(--indigo); font-weight: 650; text-decoration: none; }
.footer a:hover { text-decoration: underline; }
"""

st.markdown(f"<style>{CSS_VARS}{CSS}</style>", unsafe_allow_html=True)


# ------------------------------ HTML helpers --------------------------------


def H(s):
    """Collapse a multi-line HTML snippet so Streamlit's markdown parser never
    treats indented lines as code blocks."""
    return " ".join(line.strip() for line in s.strip().splitlines() if line.strip())


ICONS = {
    "database": '<ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M3 5v14c0 1.7 4 3 9 3s9-1.3 9-3V5"/><path d="M3 12c0 1.7 4 3 9 3s9-1.3 9-3"/>',
    "award": '<circle cx="12" cy="8" r="6"/><path d="M15.5 13.5 17 22l-5-3-5 3 1.5-8.5"/>',
    "target": '<circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/>',
    "trend": '<polyline points="22 17 13.5 8.5 8.5 13.5 2 7"/><polyline points="16 17 22 17 22 11"/>',
    "users": '<path d="M17 21v-2a4 4 0 0 0-4-4H5a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/><path d="M23 21v-2a4 4 0 0 0-3-3.87"/><path d="M16 3.13a4 4 0 0 1 0 7.75"/>',
}


def icon(name):
    return f'<svg viewBox="0 0 24 24" aria-hidden="true">{ICONS[name]}</svg>'


def spark_bars(values, color, w=112, h=36):
    """Tiny inline bar chart; last bar is emphasised."""
    n = len(values)
    gap = 5
    bw = (w - gap * (n - 1)) / n
    mx = max(values)
    rects = []
    for i, v in enumerate(values):
        bh = max(4.0, v / mx * h)
        opacity = 1.0 if i == n - 1 else 0.38
        rects.append(
            f'<rect x="{i * (bw + gap):.1f}" y="{h - bh:.1f}" width="{bw:.1f}" height="{bh:.1f}" '
            f'rx="3" fill="{color}" opacity="{opacity}"/>'
        )
    return (f'<svg class="spark" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
            f'aria-hidden="true">{"".join(rects)}</svg>')


def kpi(ico, label, value, pill_text, pill_kind, sub, accent, viz=""):
    return H(f"""
    <div class="kpi" style="--accent:{accent}">
      <div class="kpi-top"><span class="kpi-ico">{icon(ico)}</span><span class="kpi-label">{label}</span></div>
      <div class="kpi-val">{value}</div>
      <div class="kpi-foot"><span class="pill {pill_kind}">{pill_text}</span>{viz}</div>
      <div class="kpi-sub">{sub}</div>
    </div>""")


def pct_lower(base, new):
    return round((1 - new / base) * 100)


def section(num, title, anchor):
    st.markdown(f'<div class="eyebrow">{num}</div>', unsafe_allow_html=True)
    st.header(title, anchor=anchor)


def caveat(html_text, icon_char="⚠️"):
    st.markdown(H(f'<div class="caveat"><span class="ic">{icon_char}</span><div>{html_text}</div></div>'),
                unsafe_allow_html=True)


# ----------------------------------- Hero -----------------------------------

f2 = BENCH_MAE["Fold 2 (2011-12 -> 2013)"]
f2_max = max(f2.values())
wins = sum(1 for v in BENCH_MAE.values() if v["B1"] < v["M1"])
n_evals = len(BENCH_MAE)

board_rows = [
    ("B1 Median", "B1", "linear-gradient(90deg,#F59E0B,#FBBF24)", True),
    ("M1 Ridge", "M1", "linear-gradient(90deg,#6366F1,#8B5CF6)", False),
    ("B0 Global median", "B0", "#CBD5E1", False),
]
board_html = ""
for name, key, fill, is_win in board_rows:
    v = f2[key]
    tag = '<span class="win-tag">&#127942; WINNER</span>' if is_win else ""
    board_html += (f'<div class="brow"><div class="brow-top"><span>{name}{tag}</span>'
                   f'<b>${v:,}</b></div><div class="track"><div class="fill" '
                   f'style="width:{v / f2_max * 100:.0f}%;background:{fill}"></div></div></div>')

st.markdown(H(f"""
<div class="hero"><div class="hero-grid">
  <div>
    <span class="hero-pill"><span class="dot"></span>Data science case study &middot; SF public payroll 2011-2014</span>
    <h1>When a simple median <span class="hl">beats the ML model</span></h1>
    <p class="sub">Careful data-quality work, a leakage-proof feature policy, and an honest
    benchmark where the simple baseline won - and why that is the right call.</p>
    <div class="hero-badges">
      <span class="badge">Educational</span>
      <span class="badge">Open source</span>
      <span class="badge">Exploratory evaluation</span>
    </div>
    <span class="verdict"><span class="tick">&#10003;</span>Verdict: retain the baseline</span>
  </div>
</div></div>
"""), unsafe_allow_html=True)

st.markdown(H(f"""
<div class="board-card">
  <div class="bc-head"><span class="bc-title">&#127942; Fold 2 &middot; typical error (MAE)</span>
  <span class="bc-note">lower wins</span></div>
  {board_html}
  <div class="bc-foot">B1 beats M1 on MAE in {wins} of {n_evals} evaluations.</div>
</div>
"""), unsafe_allow_html=True)

st.markdown(H("""
<div class="nav">
  <a href="#summary" target="_self">Summary</a>
  <a href="#benchmark" target="_self">Benchmark</a>
  <a href="#prediction-demo" target="_self">Prediction demo</a>
  <a href="#data-quality" target="_self">Data quality</a>
  <a href="#explore-the-data" target="_self">Explore the data</a>
  <a href="#methodology-limitations" target="_self">Methodology</a>
</div>
<p class="disclaimer">Educational portfolio project. Analytical findings about a historical public
dataset - not HR, legal, or financial advice. The hosted demo shows reviewed
aggregate results only; the raw dataset is never bundled.</p>
"""), unsafe_allow_html=True)


# --------------------------------- Summary ----------------------------------

section("01 &middot; At a glance", "Summary", "summary")

f1 = BENCH_MAE["Fold 1 (2011 -> 2012)"]
y14 = BENCH_MAE["2014 (exploratory)"]
kpis = [
    kpi("database", "Records analyzed", "148,654", "4 years", "info",
        "2011-2014 &middot; 13 columns", INDIGO, spark_bars(YEAR_RECORD_COUNTS, INDIGO)),
    kpi("award", "Selected system", "B1 Median", f"{wins}/{n_evals} MAE wins", "good",
        "per-normalized-title baseline", VIOLET,
        spark_bars([f1["M1"] - f1["B1"], f2["M1"] - f2["B1"], y14["M1"] - y14["B1"]], VIOLET)),
    kpi("target", "B1 MAE &middot; Fold 2", f"${f2['B1']:,}",
        f"&#9660; {pct_lower(f2['B0'], f2['B1'])}% vs B0", "good",
        f"${f2['M1'] - f2['B1']:,} lower than Ridge M1", TEAL,
        spark_bars([f2["B1"], f2["M1"], f2["B0"]], TEAL)),
    kpi("trend", "B1 MAE &middot; 2014", f"${y14['B1']:,}",
        f"&#9660; {pct_lower(y14['B0'], y14['B1'])}% vs B0", "warn",
        "exploratory evaluation, not a holdout", PINK,
        spark_bars([y14["B1"], y14["M1"], y14["B0"]], PINK)),
]
st.markdown(f'<div class="kpi-grid">{"".join(kpis)}</div>', unsafe_allow_html=True)

st.markdown(
    "**The task:** estimate a historical record's **BasePay** from its recorded **JobTitle** "
    "and **Year** - retrospective and exploratory, not a prospective prediction. The "
    "per-title **median baseline (B1)** beat the **Ridge model (M1)** on MAE at every "
    "evaluation point, so the professional call was to **retain the baseline**."
)
caveat(EXPLORATORY_2014_BANNER)


# -------------------------------- Benchmark ---------------------------------

section("02 &middot; Head to head", "Benchmark", "benchmark")
st.markdown("**MAE by system - primary metric, lower is better.** Reviewed fixed "
            "values; the 2014 evaluation is never recomputed here.")

bench_rows = []
for evaluation, vals in BENCH_MAE.items():
    for sys_label, key in [("B1 median (selected)", "B1"), ("M1 Ridge (comparison)", "M1"),
                           ("B0 global median", "B0")]:
        bench_rows.append({"Evaluation": evaluation, "System": sys_label, "MAE": vals[key]})
bench_df = pd.DataFrame(bench_rows)
system_order = ["B1 median (selected)", "M1 Ridge (comparison)", "B0 global median"]
bench_chart = (
    alt.Chart(bench_df)
    .mark_bar(cornerRadiusEnd=4)
    .encode(
        x=alt.X("MAE:Q", title="MAE (USD) - lower is better",
                axis=alt.Axis(format="$,.0f")),
        y=alt.Y("System:N", sort=system_order, title=None),
        color=alt.Color("System:N", sort=system_order,
                        scale=alt.Scale(domain=system_order, range=[INDIGO, PINK, GRAY]),
                        legend=None),
        tooltip=["Evaluation:N", "System:N",
                 alt.Tooltip("MAE:Q", format="$,.0f", title="MAE")],
    )
    .properties(height=96)
    .facet(row=alt.Row("Evaluation:N", sort=list(BENCH_MAE.keys()), title=None,
                       header=alt.Header(labelAngle=0, labelAlign="left",
                                         labelFontWeight="bold")))
)
st.altair_chart(bench_chart, use_container_width=True)
st.caption("Hover over a bar to see the exact value.")

vcards = ""
for name, v in BENCH_MAE.items():
    gap = v["M1"] - v["B1"]
    vcards += H(f"""
    <div class="vcard"><div class="t">{name}</div>
    <div class="d">B1 wins by ${gap:,}</div>
    <div class="s">B1 ${v['B1']:,} vs M1 ${v['M1']:,} &middot; B0 ${v['B0']:,}</div></div>""")
st.markdown(f'<div class="vgrid">{vcards}</div>', unsafe_allow_html=True)

with st.expander("Secondary metric: RMSE (reviewed values)"):
    st.table(BENCH_RMSE)
    st.caption(
        "M1's slightly better RMSE reflects loss alignment (Ridge optimizes squared "
        "error; medians optimize absolute error). The pre-specified primary metric is MAE."
    )
with st.expander("How the systems were built and evaluated"):
    st.markdown(
        "- **B0** = training-fold global median. **B1 (selected)** = per-normalized-title "
        "training median with global-median fallback. **M1** = Ridge (alpha=1.0, untuned) "
        "on one-hot normalized JobTitle + scaled numeric Year. All fitting used training "
        "folds only; labels were never imputed.\n"
        "- Ablation (mixed results): with raw titles, Fold 1's per-title baseline collapsed "
        "to the global median (2011 stored titles were ALL-CAPS); in Fold 2, raw B1 was "
        "slightly better ($15,300 vs $15,600). Normalized B1 was kept for robustness.\n"
        "- 2014: 38,119 of 38,123 records scored once with the frozen pipeline; 4 excluded "
        "(BasePay label unavailable/unparseable); 834 (2.19%) used the unseen-title "
        "fallback. No tuning or reruns afterward."
    )


# ----------------------------- Prediction demo ------------------------------

section("03 &middot; Try it", "Prediction demo", "prediction-demo")
st.markdown(
    "Pick a job title and compare what the two frozen systems would estimate for a "
    f"**hypothetical {DEMO_HYPOTHETICAL_YEAR}-style record**. Both are fitted on "
    "2011-2012 development records only. **B1** (selected) is the per-normalized-title "
    "median baseline - it does not use Year. **M1** (comparison) is Ridge on normalized "
    f"JobTitle + numeric Year, fixed at {DEMO_HYPOTHETICAL_YEAR} here. Only titles with "
    f"at least {MIN_GROUP_DISPLAY} valid training records are offered."
)

if "demo_loaded" not in st.session_state:
    st.session_state.demo_loaded = False
if not st.session_state.demo_loaded:
    st.button("Load the prediction demo", type="primary",
              on_click=lambda: st.session_state.update(demo_loaded=True))
    st.caption("Models are fitted only when you load the demo (one CSV read, cached for the session).")
else:
    if not (RAW_DATA_PATH.exists() or (ASSETS_AGG.exists() and ASSETS_MODEL.exists())):
        st.info("The interactive demo needs either the local Kaggle 'Salaries.csv' or the bundled 'assets/' files. See the GitHub README for setup steps.")
    else:
        with st.spinner("Preparing demo systems (2011-2012 training data only)..."):
            art = get_artifacts()
        if "error" in art:
            st.error(art["error"])
        else:
            demo = art["demo"]
            picked = st.selectbox("Normalized job title (eligible titles only)",
                                  demo["eligible_titles"])
            b1_est = round_100(demo["medians_all"][picked])
            m1_in = pd.DataFrame({"title_norm": [picked], "Year": [DEMO_HYPOTHETICAL_YEAR]})
            m1_est = max(0, round_100(float(demo["m1"].predict(m1_in)[0])))
            n_sup = int(demo["support"][picked])
            top_v = max(b1_est, m1_est, 1)
            diff = m1_est - b1_est
            diff_txt = (f"M1 is ${abs(diff):,} {'higher' if diff > 0 else 'lower'} than B1"
                        if diff else "M1 and B1 agree")
            st.markdown(H(f"""
            <div class="cmp">
              <div class="cmp-row"><div class="cmp-top">
                <span class="cmp-name">B1 estimate<small>selected median baseline</small></span>
                <span class="cmp-val">${b1_est:,}</span></div>
                <div class="track"><div class="fill" style="width:{b1_est / top_v * 100:.0f}%;
                background:linear-gradient(90deg,{INDIGO},{VIOLET})"></div></div></div>
              <div class="cmp-row"><div class="cmp-top">
                <span class="cmp-name">M1 estimate<small>Ridge comparison, Year=2013</small></span>
                <span class="cmp-val">${m1_est:,}</span></div>
                <div class="track"><div class="fill" style="width:{m1_est / top_v * 100:.0f}%;
                background:linear-gradient(90deg,{VIOLET},{PINK})"></div></div></div>
              <div class="cmp-gap"><span class="pill info">{diff_txt}</span>
                <span class="pill good">Training support: {n_sup:,} records</span></div>
            </div>"""), unsafe_allow_html=True)
            caveat(
                "<strong>Hypothetical estimates only - not an observed salary and not HR advice.</strong> "
                "These are outputs of frozen educational systems for a hypothetical profile, not "
                "actual BasePay labels or employee records. Context: reviewed Fold 2 typical absolute "
                "error was about $15,600 (B1) and $17,700 (M1)."
            )


# ------------------------------- Data quality -------------------------------

section("04 &middot; What shaped the model", "Data quality", "data-quality")
st.markdown("Three findings shaped everything downstream (full log in `cleaning.ipynb`):")
st.markdown(H("""
<div class="fgrid">
  <div class="fcard"><div class="n">1</div><h4>Exact arithmetic identities</h4>
    <p><code>TotalPay</code> and <code>TotalPayBenefits</code> reconstruct the target, so they
    were excluded as predictors (leakage policy).</p></div>
  <div class="fcard"><div class="n">2</div><h4>Structured missingness</h4>
    <p>Benefits missing for all of 2011; Status present essentially only in 2014; all 605
    missing BasePay labels sit in 2013. Mechanisms unverified.</p></div>
  <div class="fcard"><div class="n">3</div><h4>Year-dependent title formatting</h4>
    <p>2011 titles are ALL-CAPS, so cross-year title matching required normalization.</p></div>
</div>
"""), unsafe_allow_html=True)

with st.expander("Arithmetic identity check (2011-2013, tolerance $0.01)"):
    st.table(T1_ARITHMETIC)
    st.caption("Verifies in-file arithmetic structure only; it does not establish "
               "prediction-time availability of any field.")
with st.expander("More reviewed quality facts"):
    st.markdown(
        "- 148,654 records x 13 columns; 0 full-row duplicates; `Id` unique within the "
        "file (not established as an employee identifier).\n"
        "- `Notes` is 100% empty; `Agency` is constant.\n"
        "- `Status` (2014 only): FT 22,334 / PT 15,785 / 4 missing; label meanings "
        "unverified; this app never loads the Status column.\n"
        "- Full-file diagnostics showed 4 non-numeric entries in each pay column, none "
        "in 2011-2013, so they fall in 2014; row overlap across columns was not checked.\n"
        "- Negative pay values are rare (11 / 1 / 4 / 3 across the four pay columns in "
        "2011-2013) and were recorded as-is, unclassified."
    )


# ------------------------------ Explore the data ----------------------------

section("05 &middot; Under the hood", "Explore the data", "explore-the-data")
st.markdown(
    "Development-period detail (2011-2013 only), re-rendered from the approved notebook "
    "computations - from the local CSV (fail-closed loader) or, on the hosted demo, "
    "from bundled privacy-safe aggregates. Loads only on request."
)

if "details_loaded" not in st.session_state:
    st.session_state.details_loaded = False
if not st.session_state.details_loaded:
    st.button("Load detailed charts and tables", type="primary",
              on_click=lambda: st.session_state.update(details_loaded=True))
    st.caption("One CSV read, shared with the demo and cached for the session. "
               "2014 pay rows are skipped at parse time; guards fail closed.")
else:
    if not (RAW_DATA_PATH.exists() or (ASSETS_AGG.exists() and ASSETS_MODEL.exists())):
        st.info("These detail charts need either the local Kaggle 'Salaries.csv' or the bundled 'assets/' files. See the GitHub README for setup steps.")
    else:
        with st.spinner("Loading development detail (2011-2013)..."):
            art = get_artifacts()
        if "error" in art:
            st.error(art["error"])
        else:
            st.caption(
                f"N = {art['n_dev']:,} development records. Salary figures rounded to the "
                "nearest $100; exact minimum, maximum, and mode are intentionally not shown; "
                "every histogram bin and displayed group covers at least 100 records."
            )
            source_note = ("local CSV via the fail-closed two-pass loader"
                           if art.get("source") == "live"
                           else "bundled privacy-safe aggregates (no raw data)")
            st.caption(f"Data source for this section: {source_note}.")
            tab_dist, tab_years, tab_stats = st.tabs(
                ["Distributions", "Years & job titles", "Statistics"])

            with tab_dist:
                hist_cols = st.columns(2)
                hist_colors = [INDIGO, VIOLET, TEAL, PINK]
                for i, (col, h) in enumerate(art["histograms"].items()):
                    edges = h["edges"]
                    hist_df = pd.DataFrame({
                        "bin_from": edges[:-1],
                        "bin_to": edges[1:],
                        "Records": h["counts"],
                    })
                    hist_chart = (
                        alt.Chart(hist_df)
                        .mark_bar(color=hist_colors[i % len(hist_colors)])
                        .encode(
                            x=alt.X("bin_from:Q", title="USD (coarsened bins)",
                                    axis=alt.Axis(format="$,.0f")),
                            x2="bin_to:Q",
                            y=alt.Y("Records:Q", title="Records"),
                            tooltip=[
                                alt.Tooltip("bin_from:Q", title="Bin from", format="$,.0f"),
                                alt.Tooltip("bin_to:Q", title="Bin to", format="$,.0f"),
                                alt.Tooltip("Records:Q", format=","),
                            ],
                        )
                        .properties(height=230, title=f"{col} (n = {h['n']:,})")
                    )
                    hist_cols[i % 2].altair_chart(hist_chart, use_container_width=True)
                st.caption("Hover over a bar to see the bin range and record count.")

            with tab_years:
                box_df = art["box_df"]
                box_base = alt.Chart(box_df).encode(x=alt.X("Year:O", title="Year"))
                box_tooltip = [
                    "Year:O", alt.Tooltip("n:Q", title="Records", format=","),
                    alt.Tooltip("whislo:Q", title="Whisker low", format="$,.0f"),
                    alt.Tooltip("q1:Q", title="Q1", format="$,.0f"),
                    alt.Tooltip("med:Q", title="Median", format="$,.0f"),
                    alt.Tooltip("q3:Q", title="Q3", format="$,.0f"),
                    alt.Tooltip("whishi:Q", title="Whisker high", format="$,.0f"),
                ]
                whiskers = box_base.mark_rule(color=INDIGO).encode(
                    y=alt.Y("whislo:Q", title="BasePay (USD)",
                            axis=alt.Axis(format="$,.0f")),
                    y2="whishi:Q", tooltip=box_tooltip)
                boxes = box_base.mark_bar(size=42, color="#C7D2FE", stroke=INDIGO).encode(
                    y="q1:Q", y2="q3:Q", tooltip=box_tooltip)
                medians = box_base.mark_tick(size=42, thickness=3, color=PINK).encode(
                    y="med:Q", tooltip=box_tooltip)
                box_chart = (whiskers + boxes + medians).properties(
                    height=300,
                    title="BasePay by year (aggregate boxes/whiskers; values rounded to $100)")
                st.altair_chart(box_chart, use_container_width=True)
                st.caption("Hover to see Q1, median, Q3, and whisker values (no individual points).")
                st.caption("Three annual snapshots, shown descriptively; no trend is claimed.")
                st.markdown("**BasePay by year**")
                st.dataframe(art["by_year"], use_container_width=True)
                st.markdown(f"**Top {TOP_TITLES_DISPLAY} job titles**")
                st.dataframe(art["top_titles"], use_container_width=True)
                st.caption(
                    f"Labels exactly as stored; only titles with >= {MIN_GROUP_DISPLAY} valid "
                    f"records are shown ({art['suppressed_titles']:,} suppressed)."
                )
                st.markdown("**Casing diagnostic**")
                st.dataframe(art["casing"], use_container_width=True)
                st.caption(
                    "Casing variants concentrate in different years; semantic equivalence "
                    "remains unverified."
                )

            with tab_stats:
                st.markdown("**Summary statistics**")
                st.dataframe(art["stats"], use_container_width=True)
                st.markdown("**Sign summary**")
                st.dataframe(art["signs"], use_container_width=True)
                st.markdown("**IQR flags (descriptive only)**")
                st.dataframe(art["iqr"], use_container_width=True)
                st.caption(
                    "IQR flags are descriptive only - they do not establish data errors; "
                    "no rows were removed or capped. The all-vs-excluding columns are a "
                    "sensitivity summary, not a cleaned result."
                )


# ------------------- Local validation (owner-only, env-gated) ---------------

if os.environ.get("SF_PARITY_CHECK") == "1":
    st.header("Local validation - Fold 2 parity check (owner only)")
    st.markdown(
        "Visible only because SF_PARITY_CHECK=1 was set at launch. Scores the demo-built "
        "systems on the 2013 development validation records and compares rounded "
        "aggregates with the reviewed Fold 2 metrics. Runs once per session; never "
        "accesses 2014; never tunes."
    )
    if "parity_result" in st.session_state:
        result = st.session_state.parity_result
    else:
        result = None
        if st.button("Run the one-time parity check"):
            with st.spinner("Scoring 2013 validation records..."):
                st.session_state.parity_result = run_parity_check(*file_signature())
            result = st.session_state.parity_result
    if result is not None:
        if "error" in result:
            st.error(result["error"])
        else:
            table = pd.DataFrame({"computed_$": result["computed"],
                                  "reviewed_$": result["reviewed"]})
            table["match"] = table["computed_$"] == table["reviewed_$"]
            st.dataframe(table, use_container_width=True)
            st.caption(f"Validation records scored: {result['val_n']:,}.")
            if bool(table["match"].all()):
                st.success("All rounded aggregate metrics match the reviewed Fold 2 results.")
            else:
                st.error("Discrepancy against reviewed Fold 2 metrics. Per policy: stop and "
                         "report this result; do not tune to force a match.")


# ------------------------------- Methodology --------------------------------

section("06 &middot; How it was done", "Methodology & limitations", "methodology-limitations")
st.markdown(H("""
<div class="steps">
  <div class="step"><div class="i">STEP 01</div><h5>Propose</h5><p>Every analysis was written up before it was run.</p></div>
  <div class="step"><div class="i">STEP 02</div><h5>Approve</h5><p>Scope and privacy limits were signed off first.</p></div>
  <div class="step"><div class="i">STEP 03</div><h5>Run locally</h5><p>Executed by the author; original CSV never modified.</p></div>
  <div class="step"><div class="i">STEP 04</div><h5>Review</h5><p>Results interpreted only after review.</p></div>
</div>
"""), unsafe_allow_html=True)
st.markdown(
    "- **Process:** nothing was removed, capped, or imputed.\n"
    "- **Privacy:** no names, IDs, raw rows, observed individual salaries, or actual "
    "labels anywhere; 100-record display threshold; salary summaries rounded to $100; "
    "only aggregates and fitted demo artifacts are cached, in memory, keyed by the "
    "file's size and modification time.\n"
    "- **Honest evaluation:** MAE primary, RMSE secondary; no p-values anywhere by "
    "decision; the 2014 result is exploratory with disclosed prior exposure."
)
with st.expander("Data access in this app (fail-closed two-pass loading)"):
    st.markdown(
        "Pass 1 reads only the Year column; pass 2 skips all non-2011-2013 data lines "
        "at parse time and reads only allowlisted columns (never EmployeeName or Id). "
        "The file's raw bytes are necessarily scanned; 2014 pay rows are never parsed "
        "into the development DataFrame, and no new 2014 pay statistic is computed or "
        "displayed. If any layout or count guard fails, the app stops with an error - "
        "there is no fallback that parses 2014 pay values."
    )
with st.expander("Known limitations and open questions"):
    st.markdown(
        "- Row grain / entity identity unresolved: records are not claimed to be "
        "independent employees.\n"
        "- Prediction-time availability of every field is unverified - hence the "
        "retrospective, exploratory framing.\n"
        "- Status codes, negative/zero pay values, and the low-pay BasePay cluster "
        "remain unexplained without source documentation.\n"
        "- Semantic equivalence of casefold-merged titles is unverified.\n"
        "- Responsive behavior (360/768/1280 px), contrast ratios, and demo/notebook "
        "parity are design targets until actually checked."
    )


# ---------------------------------- Footer ----------------------------------

st.markdown(H("""
<div class="footer">
Data: <a href="https://www.kaggle.com/datasets/kaggle/sf-salaries" target="_blank" rel="noopener">SF Salaries dataset, Kaggle</a>
- dataset created and owned by its Kaggle publisher, not the project author.<br>
Author: <a href="https://www.linkedin.com/in/arshi-n" target="_blank" rel="noopener">Arshi Nisar</a>
- project analysis and dashboard.<br>
Code: <a href="https://github.com/arshi246/employee-salaries-case-study" target="_blank" rel="noopener">GitHub repository</a>
&middot; Live demo: <a href="https://employee-salaries-case-study.streamlit.app/" target="_blank" rel="noopener">employee-salaries-case-study.streamlit.app</a><br>
Educational project - the hosted demo shows reviewed aggregate results only; the raw dataset is never bundled. Not HR, legal, or financial advice.
</div>
"""), unsafe_allow_html=True)
