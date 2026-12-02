# Environment Notes — SF Salaries Project

Author: Arshi Nisar. These notes record only what was verified from the local runtime; unverified items are marked as such rather than guessed.

## Verified package versions

Printed by the notebooks during the author's local runs:

| Item | Version | Verification source |
|---|---|---|
| Python | 3.13.7 (`tags/v3.13.7:bcee1c3`, MSC v.1944, 64-bit AMD64) | printed by the notebook kernel (shared by the author) |
| pandas | 2.3.2 | printed by `cleaning.ipynb` and `modeling.ipynb` |
| numpy | 2.3.2 | printed by `modeling.ipynb` |
| scikit-learn | 1.7.2 | printed by `modeling.ipynb` |
| matplotlib | 3.10.6 | printed by the notebook kernel (shared by the author) |
| streamlit | 1.66.1 | version output shared by the author from the local environment |
| altair | 6.3.0 | printed via `altair.__version__` by the author from the local environment |

## Operating system (verified from author's PowerShell output)

| Property | Value |
|---|---|
| Caption | Microsoft Windows 10 Pro |
| Version | 10.0.19045 |
| BuildNumber | 19045 |
| OSArchitecture | 64-bit |

Source: `Get-CimInstance -ClassName Win32_OperatingSystem` output shared by the author from the local machine.


## Setup

1. Create and activate a virtual environment (any standard tool: `venv`, `conda`, etc.).
2. Install dependencies from the project's `requirements.txt`. **Pinned (all verified):** pandas, numpy, scikit-learn, matplotlib, streamlit, altair. **Unpinned:** `ipykernel` (needed only so VS Code can execute the notebooks; version not pinned):

   ```
   pip install -r requirements.txt
   ```

   Python itself was verified as 3.13.7; use that version (or document any deviation).

## Data placement

- Download `Salaries.csv` from the Kaggle "SF Salaries" dataset page (`kaggle/sf-salaries`; login required). Record your retrieval date and the dataset version shown on the page.
- Place the file **unchanged** in the project root, next to the notebooks (`RAW_DATA_PATH = Path("Salaries.csv")`).
- Do not commit the CSV to any repository; it contains employee-level data and is excluded from the project's publication policy.

## Run order

1. `cleaning.ipynb` — top to bottom. Read-only: it never modifies the CSV and saves nothing.
2. `modeling.ipynb` — top to bottom. The final section (2014 evaluation) is a **single-run** cell by project policy: no tuning, reruns, or revisions after seeing its result.
3. Optional — dashboard: `streamlit run app.py` from the project root.

## Dashboard (`app.py`)

- Files: `app.py` in the project root, plus `.streamlit/config.toml` (a folder named `.streamlit` next to `app.py`). The config binds the server to `127.0.0.1` — local-only by project policy; do not expose, deploy, or publish.
- First screen renders from fixed reviewed constants with no CSV read; detail charts and the prediction demo load only on a button click and share one cached, fail-closed CSV read (2014 pay rows are skipped at parse time; guards stop the app on any mismatch).
- The one-time Fold 2 parity check is hidden unless the app is launched with the environment variable `SF_PARITY_CHECK=1` (PowerShell: `$env:SF_PARITY_CHECK="1"; streamlit run app.py`). It runs once per session on an explicit click and never accesses 2014. **Status: run once by the author and passed** — all four rounded metrics matched the reviewed Fold 2 results on 37,001 validation records.
- The app writes nothing to disk and never caches the raw DataFrame.
- Hosting: a public demo runs on Streamlit Community Cloud from the GitHub repository. The repo's `.python-version` file (containing `3.13`) pins the cloud build to Python 3.13 — matching the verified local version — because Python 3.14 lacked prebuilt wheels for the pinned pandas and forced slow source builds.
- Hosted-demo data: the dataset is never uploaded. Run `python export_demo_assets.py` locally (CSV present, venv active) to regenerate `assets/aggregates.json` + `assets/m1_model.joblib` — privacy-safe aggregates and fitted model coefficients only — then commit and push; the hosted demo serves its charts and prediction demo from these assets.

## Reproducibility notes

- Seed: 42, stated in `modeling.ipynb`; the current pipelines are deterministic, so the seed is precautionary.
- All analysis transformations operate on temporary in-memory copies; no cleaned or derived dataset is written to disk.
- Dollar metrics in reports are rounded to the nearest $100; display-suppression thresholds (titles < 100 records; histogram bins ≥ 100 records) are set as named constants in the notebooks.
- Known display note: very long notebook outputs may be truncated by VS Code's default `notebook.output.textLineLimit`; use "View as a scrollable element" to copy full outputs.
