# SF Salaries — An Evidence-Gated Payroll Data Analysis and Baseline-vs-Model Benchmark

**Project author / analyst:** [Arshi Nisar](https://www.linkedin.com/in/arshi-n)
**Status:** Published by the author — [Live demo](https://employee-salaries-case-study.streamlit.app/) · [Source code (GitHub)](https://github.com/arshi246/employee-salaries-case-study). The raw dataset and all employee-level data remain unpublished and are never redistributed.

**Dataset attribution (separate from project authorship):** This project analyzes the public "SF Salaries" dataset published on Kaggle (`kaggle/sf-salaries`), containing San Francisco city employee compensation records for 2011–2014. The dataset page displays a **CC0: Public Domain** license (to be re-verified before any release). The project author did **not** create and does **not** own the dataset. The raw CSV is **not** included in this repository and must be downloaded from Kaggle directly (login required).

> **Disclaimer:** This is an educational portfolio project. All outputs are analytical findings about a historical public dataset — not professional HR, compensation, legal, or financial advice. No real salary-setting decision is supported.

---

## 1. Problem statement

> "For a held-out historical salary record, use its recorded JobTitle and Year to estimate its recorded BasePay, so the analyst can compare this regression benchmark with simple median baselines."

This framing is deliberately **retrospective and exploratory**. The file's documentation does not establish when labels or features would have been available at historical model-fit times, so this is **not** a verified start-of-year or prospective salary prediction, and **no employee-level or unseen-employee generalization is claimed**. Records are the evaluation unit; whether one row equals one employee-year is unverified.

## 2. Deliverables

| File | Purpose |
|---|---|
| `cleaning.ipynb` | Read-only data understanding: schema, missingness, duplicates, univariate profiling, diagnostics. Never modifies the CSV. |
| `modeling.ipynb` | Separate notebook: frozen feature policy, forward-chaining development folds, baselines vs Ridge, one-time 2014 exploratory temporal evaluation. |
| `app.py` | Local-only Streamlit dashboard: single-page portfolio case study presenting the reviewed results (see Section 6). |
| `.streamlit/config.toml` | Dashboard theme plus `server.address = "127.0.0.1"` for localhost-bound local runs. |
| `export_demo_assets.py` | Local script that generates `assets/` (privacy-safe aggregates + frozen demo model) so the hosted demo works without the raw dataset. |
| `README.md` | This document. |
| `ENVIRONMENT.md` | Verified environment versions and reproduction steps. |

## 3. Privacy and data-handling policy (applied throughout)

- No employee names, IDs, raw rows, or individual salary values are displayed in any output, and none are committed to the repository.
- Names/IDs were never used as model features.
- Display suppression: job titles shown only with ≥ 100 records; histogram bins cover ≥ 100 records each with rounded outer edges; salary summaries rounded to the nearest $100 where mandated.
- The original CSV was never modified; all transformations ran on temporary in-memory copies; no cleaned/derived dataset was saved.

## 4. Key findings

Labels: **[OBSERVED]** = directly supported by executed output · **[DERIVED]** = arithmetic deduction from observed aggregates · **[HYPOTHESIS]** = plausible, unconfirmed · **[NEEDS VALIDATION]** = requires external evidence.

### Data structure and quality
- [OBSERVED] 148,654 records × 13 columns; 2011–2014 (36,159–38,123 records/year); 0 full-row duplicates; `Id` unique within the file (not established as an employee identifier).
- [OBSERVED] `Notes` is 100% empty; `Agency` is constant (1 value).
- [OBSERVED] `Benefits` missingness was concentrated in 2011 (all 36,159 records of that year; none originally missing in 2012–2014); the cause/mechanism is unverified. `Status` is present essentially only in 2014 (FT 22,334 / PT 15,785; 4 missing; label meanings unverified).
- [OBSERVED] `BasePay` has 605 missing values; all observed missing BasePay values were in 2013 (1.61% of that year). The pattern is associated with Year, but the missingness mechanism is unknown [NEEDS VALIDATION].
- [OBSERVED] In 2011–2013, all four pay columns parsed numerically with zero failures. The full-file diagnostics showed 4 non-numeric entries in each pay column; [DERIVED] since none fall in 2011–2013, those parse failures fall in 2014. Row overlap across the four columns was **not** checked, so it is not claimed that the same four rows failed in every column. Separately, the 2014 evaluation directly excluded 4 records because their **BasePay** labels were unavailable/unparseable.
- [OBSERVED] Arithmetic identities hold exactly in 2011–2013 on eligible rows: `TotalPay = BasePay + OvertimePay + OtherPay` (109,926/109,926 within $0.01) and `TotalPayBenefits = TotalPay + Benefits` (74,372/74,372). Consequence: the total columns are target-derived and were excluded as predictors.

### Distributions (2011–2013 development subset; N = 110,531)
- [OBSERVED] `BasePay` (n = 109,926): mean $66,242.58, median $64,957.53, skewness 0.412 — but the histogram is clearly **bimodal** (a low-pay cluster plus a main mode near $55k–70k). Near-normal moments masked this shape. Only 872 exact zeros (0.79%), so the low cluster is mostly small-positive values; its cause (e.g., part-year work) is [HYPOTHESIS]/[NEEDS VALIDATION].
- [OBSERVED] `OvertimePay`: 52.35% zeros, median $0, skewness 4.233 — zero-inflated with a long right tail (confirmed visually).
- [OBSERVED] `OtherPay`: 27.20% zeros, skewness 8.966, excess kurtosis 165.3; mean-minus-median = 339.91% of the median. Its visual histogram shape was **not** recorded as observed in the project log.
- [OBSERVED] `Benefits` (n = 74,372, structurally 2012–2013): left-skewed (−0.327) and bimodal — near-zero spike plus main mode ≈ $28k–38k.
- [OBSERVED] Negative values are rare and were left as-is, unclassified: BasePay 11, OvertimePay 1, OtherPay 4, Benefits 3.
- [OBSERVED] IQR flags (k=1.5, pooled fences, flag-only): BasePay 0.72% above; OvertimePay 13.49%; OtherPay 10.20%; Benefits ≈ 48 records [DERIVED]. For zero-inflated columns these flags describe distribution shape, not confirmed anomalies. **No records were removed, capped, or altered.**

### Job titles
- [OBSERVED] 2,159 raw title levels overall; in 2011–2013, 2,123 stored levels reduce to 1,603 after strip+casefold — evidence that formatting inflates cardinality (semantic equivalence of merged labels not claimed).
- [OBSERVED] For the three checked casing pairs, variants were concentrated in different years (ALL-CAPS essentially only in 2011; mixed-case from 2012 onward; counts below the suppression threshold not shown). Semantic equivalence of the paired labels remains unverified, and normalization is not claimed to be universally required — its effect was assessed empirically via the pre-specified ablation below.
- [OBSERVED] Long tail: 1,895 of 2,123 development-period titles have < 100 records (28.42% of rows).

### Benchmark results (record-level; dollar metrics rounded to nearest $100)

Frozen systems, matching the actual `modeling.ipynb` code: **B0** = global BasePay median computed from training-fold labels only; **B1 (selected)** = per-normalized-title median computed from training-fold labels only, with the training-fold global median as fallback for unseen titles; **M1** = Ridge (α = 1.0, untuned) on sparse one-hot normalized JobTitle (`OneHotEncoder(handle_unknown="ignore")`, fitted on the training fold) plus numeric ordinal Year standardized with a `StandardScaler` fitted on the training fold. Primary metric MAE; secondary RMSE (never described as "accuracy").

| Evaluation | n | B0 MAE | B1 MAE | M1 MAE | B1 RMSE | M1 RMSE |
|---|---|---|---|---|---|---|
| Fold 1: train 2011 → validate 2012 | 36,766 | $33,200 | **$23,000** | $24,400 | $34,500 | $33,400 |
| Fold 2: train 2011–12 → validate 2013 | 37,001 | $35,300 | **$15,600** | $17,700 | $25,000 | $24,700 |
| 2014 exploratory temporal evaluation | 38,119 | $35,100 | **$15,800** | $16,700 | $26,800 | $26,500 |

- [OBSERVED] Pre-specified ablation — results were **mixed**: with raw (unnormalized) titles, Fold 1's per-title baseline collapsed to the global median (no stored-title overlap between 2011 and 2012), but in Fold 2 raw B1 was slightly **better** ($15,300 vs $15,600 MAE); a recency-composition effect is one possible explanation [HYPOTHESIS]. Normalized B1 was retained for the stated robustness reason (avoiding the Fold-1-style failure mode), not because normalization always improved scores.
- [OBSERVED] 2014 evaluation details: 38,119/38,123 records scored; 4 records excluded because their BasePay labels were unavailable/unparseable (never imputed); 834 records (2.19%) used B1's unseen-title fallback. Single frozen run; no tuning or reruns afterward.

### Conclusion — retain the baseline
On the primary metric, the simple per-normalized-title median (B1) beat the Ridge model at every evaluation point (+$1,400, +$2,100, +$900 in M1's MAE). M1's consistently slightly better RMSE reflects loss alignment (squared vs absolute error), not superiority on the pre-specified metric. **The professional conclusion is to retain the baseline**: with only JobTitle and Year available as defensible inputs, a median-per-title summary is the better system, and added model complexity is not justified.

**The 2014 result is an exploratory temporal evaluation with disclosed prior exposure — not an untouched final holdout, prospective prediction, or unseen-employee test.**

## 5. Checks actually run vs checks proposed only

**Actually run (locally by the author; outputs reviewed in the project log):**
- Schema/missingness/duplicate audit; missingness-by-year crosstabs (Benefits, Status); pay-column parse diagnostics and overlap counts; univariate pay profile with privacy-aware histograms; IQR flagging with sensitivity comparisons; BasePay-by-year and top-title summaries; casing-by-year diagnostic; arithmetic identity checks; two forward-chaining development folds with a raw-vs-normalized ablation; one frozen 2014 evaluation.
- **No separate automated test suite (e.g., pytest/CI) was run.** Reliability measures exist as defensive guards inside the notebooks (file-existence checks, column-existence checks, zero-IQR/minimum-n guards, unknown-category handling) and were exercised only through the notebook runs themselves.

**Proposed but intentionally not run:**
- Pay-column correlation heatmaps (P2.2 — judged low-value after the identity check); low-pay-cluster cutoff analysis (P2.5 — arbitrary cutoff risked unsupported interpretations); all Phase-4 inferential tests (post-hoc group selection, unresolved record dependence, and no decision requiring them — group summaries remain descriptive; no p-values or CIs are reported anywhere); semantic verification of normalized title merges; hyperparameter tuning.

## 6. Interactive dashboard (local-only companion)

`app.py` is a single-page Streamlit case study of the reviewed results: hero summary with the "retain the baseline" verdict, a Fold 2 scoreboard, KPI cards, an interactive benchmark chart (Altair, hover tooltips), a hypothetical prediction demo, and the data-quality/methodology story. Run it locally with `streamlit run app.py` (the bundled `.streamlit/config.toml` binds local runs to `127.0.0.1`). A hosted demo runs at https://employee-salaries-case-study.streamlit.app/ — the raw dataset is never bundled; instead, `export_demo_assets.py` (run locally) writes `assets/` containing only privacy-safe reviewed aggregates ($100-rounded tables, ≥100-record histogram bins, per-title medians for ≥100-record titles) plus the frozen demo model's coefficients, so the hosted demo is fully interactive without any raw data. With the local CSV present, the app computes everything live via the fail-closed loader instead. The `.python-version` file pins the cloud build to Python 3.13, matching the verified local version.

**Content policy:** frozen reviewed scores (including the 2014 evaluation) are displayed as fixed constants and never recomputed. Development-detail charts and the demo load only on an explicit button click; both share one cached CSV read (cache keyed by file size + modification time; the raw DataFrame itself is never cached, and nothing is written to disk).

**Data access:** a fail-closed two-pass loader. Pass 1 reads only the `Year` column; pass 2 skips all non-2011-2013 data lines at parse time and reads only allowlisted columns (never `EmployeeName` or `Id`). The file's raw bytes are necessarily scanned; 2014 pay rows are never parsed into the development DataFrame and no new 2014 pay statistic is computed or displayed. If the physical line layout or exact year counts do not match expectations, the app stops with a safe error — there is no fallback that parses 2014 pay values.

**Prediction demo:** B1 (selected per-normalized-title median baseline; does not use Year) and M1 (Ridge comparison; normalized title + Year fixed at 2013), both fitted on 2011-2012 valid labels only. Only normalized titles with at least 100 valid training records are offered; outputs are $100-rounded hypothetical estimates with the training-support count, labelled as not observed salaries and not HR advice.

**Verification status:** the author has run the app locally during design iterations. The one-time Fold 2 parity check (hidden unless launched with `SF_PARITY_CHECK=1`; never accesses 2014) **was run once by the author and passed**: on 37,001 validation records, all four rounded aggregate metrics computed by the dashboard-built systems matched the reviewed Fold 2 results exactly (B1 MAE $15,600; M1 MAE $17,700; B1 RMSE $25,000; M1 RMSE $24,700). Responsive behavior at 360/768/1280 px and contrast ratios remain design targets until actually checked and reported.

## 7. Unresolved limitations (recorded, not resolved)

1. **Row grain / entity identity:** no reliable person key; same-person repetition across and within years is possible, so records were never treated as independent employees.
2. **Prediction-time availability:** unverified for every field; hence the exploratory retrospective framing throughout.
3. **Exposure ledger for 2014:** before evaluation, the project had already seen full-file **schema/quality metadata and parseability counts** (dtypes, missing counts, unique counts, non-numeric-entry counts for all columns including the target), while **pay-distribution summaries were restricted to 2011–2013**. Also seen before evaluation: 2014 Status/missingness aggregates and — via a recorded **scope deviation** — the out-of-scope 2014 JobTitle-count output for the top titles. 2014 therefore cannot be called untouched or independent.
4. **Semantics:** meanings of `Status` codes, negative/zero pay values, and the low-pay BasePay cluster remain unverified.
5. **No inferential statistics:** differences described in this README are descriptive; no significance or uncertainty claims are made.
6. **Temporal scope:** 3–4 annual snapshots; no trend or seasonality claims.

## 8. Decisions and trade-offs (interview notes)

- Excluded `TotalPay`/`TotalPayBenefits` after proving (not assuming) they are arithmetic functions of the target.
- Excluded contemporaneous pay components on availability grounds even though they would "improve" scores — a deliberate leakage-over-leaderboard choice.
- Chose IQR flags over mean/SD z-scores for skewed pay data, and kept the flags strictly descriptive: they do not establish data errors, the analysis did not prove what the flagged values represent, and no rows were removed or capped.
- Skipped hypothesis tests rather than reporting post-hoc p-values with violated independence assumptions.
- Reported a model that lost to its baseline, with the reasons, instead of tuning until it won.

## 9. Reproduction

See `ENVIRONMENT.md`. Summary: download `Salaries.csv` from the Kaggle dataset page (login required), place it in the project root next to the notebooks, run `cleaning.ipynb` top-to-bottom, then `modeling.ipynb` top-to-bottom. Seed 42 is set where relevant; current pipelines are deterministic. The dashboard is optional: `streamlit run app.py` from the project root (localhost-only via `.streamlit/config.toml`).

## 10. License and publication status

- Dataset: CC0: Public Domain as displayed on the Kaggle page. The raw CSV and any employee-level data are never redistributed through this project — the repository and the hosted demo contain code and reviewed aggregate results only.
- Project publication: **published by the author (November 2026)** — source code at https://github.com/arshi246/employee-salaries-case-study and a hosted demo at https://employee-salaries-case-study.streamlit.app/.
