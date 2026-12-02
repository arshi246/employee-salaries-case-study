"""Export privacy-safe reviewed aggregates + the frozen demo model for the
hosted dashboard.

Run LOCALLY (venv active), from the project root with Salaries.csv present:

    python export_demo_assets.py

Creates:
    assets/aggregates.json   - reviewed aggregate tables, histogram bin counts,
                               and per-title medians (titles with >= 100 valid
                               2011-2012 training records only; medians rounded
                               to the nearest $100)
    assets/m1_model.joblib   - the frozen Ridge demo model (fitted coefficients
                               only; contains no raw rows)

No raw rows, employee names, IDs, or individual salaries are written. The
logic below mirrors app.py exactly (same fail-closed loader, same approved
scopes and thresholds).
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RAW_DATA_PATH = Path("Salaries.csv")
ASSETS_DIR = Path("assets")
ALLOWED_COLUMNS = ["Year", "JobTitle", "BasePay", "OvertimePay", "OtherPay", "Benefits"]
DEV_YEARS = [2011, 2012, 2013]
DEMO_TRAIN_YEARS = [2011, 2012]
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


def round_100(x):
    return int(round(float(x) / 100.0) * 100)


def load_dev_frame():
    """Fail-closed two-pass loader (identical policy to app.py)."""
    if not RAW_DATA_PATH.exists():
        raise SystemExit("FAILED: Salaries.csv not found in the project root.")
    with open(RAW_DATA_PATH, "rb") as fh:
        physical_lines = sum(1 for _ in fh)
    years = pd.read_csv(RAW_DATA_PATH, usecols=["Year"], low_memory=False)["Year"]
    if len(years) != EXPECTED_TOTAL_RECORDS:
        raise SystemExit(f"FAILED: expected {EXPECTED_TOTAL_RECORDS:,} records, found {len(years):,}.")
    if physical_lines != len(years) + 1:
        raise SystemExit("FAILED: ambiguous physical line layout; stopping (no fallback).")
    keep_rows = set(years.index[years.isin(DEV_YEARS)])
    del years
    if len(keep_rows) != EXPECTED_DEV_TOTAL:
        raise SystemExit("FAILED: unexpected development row count in pass 1.")

    def _skip(line_idx):
        return line_idx != 0 and (line_idx - 1) not in keep_rows

    dev = pd.read_csv(RAW_DATA_PATH, usecols=ALLOWED_COLUMNS, skiprows=_skip, low_memory=False)
    counts = dev["Year"].value_counts().to_dict()
    if len(dev) != EXPECTED_DEV_TOTAL or counts != EXPECTED_DEV_COUNTS:
        raise SystemExit("FAILED: second-pass year counts mismatch; stopping (no fallback).")
    return dev


def main():
    dev = load_dev_frame()
    n_dev = len(dev)
    pay_numeric = {c: pd.to_numeric(dev[c], errors="coerce") for c in PAY_COLUMNS}

    stats_rows, sign_rows, iqr_rows = [], [], []
    for col, s in pay_numeric.items():
        v = s.dropna()
        stats_rows.append({
            "column": col,
            "non_missing": f"{int(s.notna().sum()):,}",
            "missing": f"{int(s.isna().sum()):,}",
            "missing_%": round(s.isna().mean() * 100, 2),
            "mean_$": round_100(v.mean()), "median_$": round_100(v.median()),
            "std_$": round_100(v.std()),
            "Q1_$": round_100(v.quantile(0.25)), "Q3_$": round_100(v.quantile(0.75)),
            "skew": round(v.skew(), 2),
        })
        sign_rows.append({
            "column": col,
            "negative": f"{int((v < 0).sum()):,}",
            "zero": f"{int((v == 0).sum()):,} ({(v == 0).mean() * 100:.1f}%)",
            "positive": f"{int((v > 0).sum()):,}",
            "denominator (non-missing)": f"{len(v):,}",
        })
        if len(v) >= 30:
            q1, q3 = v.quantile(0.25), v.quantile(0.75)
            iqr = q3 - q1
            if iqr > 0:
                lo, hi = q1 - IQR_K_PRIMARY * iqr, q3 + IQR_K_PRIMARY * iqr
                kept = v[(v >= lo) & (v <= hi)]
                iqr_rows.append({
                    "column": col, "fence_high_$": round_100(hi),
                    "flagged_above": f"{int((v > hi).sum()):,} ({(v > hi).mean() * 100:.2f}%)",
                    "far_out_k3": f"{int((v > q3 + IQR_K_FAR_OUT * iqr).sum()):,}",
                    "mean_all_$": round_100(v.mean()), "mean_excl_$": round_100(kept.mean()),
                    "median_all_$": round_100(v.median()), "median_excl_$": round_100(kept.median()),
                })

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
        m_counts, m_edges, acc = [], [float(edges[0])], 0
        for c, right in zip(counts, edges[1:]):
            acc += int(c)
            if acc >= MIN_BIN_COUNT:
                m_counts.append(acc)
                m_edges.append(float(right))
                acc = 0
        if acc > 0 and m_counts:
            m_counts[-1] += acc
            m_edges[-1] = float(edges[-1])
        if m_counts and min(m_counts) >= MIN_BIN_COUNT:
            histograms[col] = {"edges": m_edges, "counts": m_counts, "n": int(v.size)}

    bp = pay_numeric["BasePay"]
    year_rows, box_rows = [], []
    for year in DEV_YEARS:
        mask = dev["Year"] == year
        total = int(mask.sum())
        v = bp[mask].dropna()
        year_rows.append({
            "Year": int(year), "records": f"{total:,}", "valid_BasePay": f"{len(v):,}",
            "missing": f"{total - len(v):,}",
            "mean_$": round_100(v.mean()), "median_$": round_100(v.median()),
        })
        q1, med, q3 = v.quantile(0.25), v.median(), v.quantile(0.75)
        iqr = q3 - q1
        box_rows.append({
            "Year": int(year), "n": int(len(v)),
            "whislo": round_100(v[v >= q1 - 1.5 * iqr].min()),
            "q1": round_100(q1), "med": round_100(med), "q3": round_100(q3),
            "whishi": round_100(v[v <= q3 + 1.5 * iqr].max()),
        })

    frame = pd.DataFrame({"JobTitle": dev["JobTitle"], "BasePay_num": bp})
    records_per_title = frame.groupby("JobTitle").size()
    valid_groups = frame.dropna(subset=["BasePay_num"]).groupby("JobTitle")["BasePay_num"]
    valid_counts = valid_groups.size()
    top = valid_counts[valid_counts >= MIN_GROUP_DISPLAY].sort_values(ascending=False).head(TOP_TITLES_DISPLAY)
    title_rows = [{
        "JobTitle": t, "records": f"{int(records_per_title.get(t, 0)):,}",
        "valid_BasePay": f"{int(valid_counts[t]):,}",
        "mean_$": round_100(valid_groups.get_group(t).mean()),
        "median_$": round_100(valid_groups.get_group(t).median()),
    } for t in top.index]

    casing_rows = []
    for a, b in CASING_PAIRS:
        for label in (a, b):
            counts = dev.loc[dev["JobTitle"] == label, "Year"].value_counts()
            row = {"stored label": label}
            for year in DEV_YEARS:
                c = int(counts.get(year, 0))
                row[str(year)] = f"{c:,}" if c >= MIN_GROUP_DISPLAY else f"<{MIN_GROUP_DISPLAY} (suppressed)"
            casing_rows.append(row)

    # Frozen demo systems (2011-2012 training only; labels never imputed)
    train = dev[dev["Year"].isin(DEMO_TRAIN_YEARS)].copy()
    train["BasePay_num"] = pd.to_numeric(train["BasePay"], errors="coerce")
    train = train.dropna(subset=["BasePay_num"])
    train["title_norm"] = train["JobTitle"].str.strip().str.casefold()
    support = train.groupby("title_norm").size()
    medians = train.groupby("title_norm")["BasePay_num"].median()
    eligible = sorted(support[support >= MIN_GROUP_DISPLAY].index.tolist())

    preprocessor = ColumnTransformer(transformers=[
        ("title", OneHotEncoder(handle_unknown="ignore"), ["title_norm"]),
        ("year", StandardScaler(), ["Year"]),
    ])
    m1 = Pipeline(steps=[("preprocess", preprocessor), ("ridge", Ridge(alpha=RIDGE_ALPHA))])
    m1.fit(train[["title_norm", "Year"]], train["BasePay_num"])

    payload = {
        "n_dev": n_dev,
        "stats": stats_rows, "signs": sign_rows, "iqr": iqr_rows,
        "histograms": histograms, "by_year": year_rows, "box_df": box_rows,
        "top_titles": title_rows,
        "suppressed_titles": int((valid_counts < MIN_GROUP_DISPLAY).sum()),
        "casing": casing_rows,
        "demo": {
            "eligible_titles": eligible,
            # Medians rounded to $100 (same rounding the app displays).
            "medians": {t: round_100(medians[t]) for t in eligible},
            "support": {t: int(support[t]) for t in eligible},
            "n_train": int(len(train)),
        },
    }

    ASSETS_DIR.mkdir(exist_ok=True)
    (ASSETS_DIR / "aggregates.json").write_text(json.dumps(payload, indent=1))
    joblib.dump(m1, ASSETS_DIR / "m1_model.joblib")
    print(f"OK: wrote assets/aggregates.json ({len(eligible)} eligible demo titles) "
          f"and assets/m1_model.joblib. No raw rows, names, IDs, or individual salaries included.")


if __name__ == "__main__":
    main()
