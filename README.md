# LUXE Hotel — Reservation Intelligence Dashboard V4

A Streamlit analytics dashboard for hotel reservation cancellations. V4 makes the hotel ambience visibly present, applies a champagne-gold interface palette, and uses a locally bundled GSAP motion layer.

## What changed in V4

V4 corrects the interaction layer rather than simply adding more CSS selectors. The earlier implementation looked unchanged because its bootstrap targeted the parent document and its repeated scroll-plugin refresh could restore the previous scroll position during page updates. V4 runs against the active Streamlit document and includes browser-tested interactions.

- **Hotel ambience is visible**: the lobby photo now appears both behind the application and in the hero banner with a lighter, contrast-tested overlay.
- **The motion engine is observable**: the brand bar and sticky navigation show whether GSAP is active, in accessible reduced-motion mode, or in fallback mode. The footer marks this release as V4.
- **GSAP 3.15.1 is bundled locally**: no external CDN request is needed for the motion engine. The build uses GSAP core for pointer motion and a lightweight scroll listener for progress; this avoids repeatedly refreshing a scroll plugin during Streamlit rerenders.
- **The interaction bootstrap targets the active app document**: `st.html` inserts content directly into Streamlit's page, so the script uses `window` and `document` instead of `window.parent.document`.
- **Magnetic buttons**: buttons move subtly toward the pointer, with bounded movement.
- **Cursor spotlight and custom cursor**: soft champagne light follows the pointer; ring feedback expands over interactive elements. Desktop precision-pointer only.
- **Tilt cards**: metric and insight cards tilt gently with pointer position and return with spring easing.
- **Scroll reveal**: hero, KPI cards, charts, and insight cards reveal as they enter the viewport. Elements remain visible if JavaScript is unavailable.
- **Sticky top navigation**: app navigation remains available while scrolling.
- **Hover feedback and dropdowns**: controls use champagne-gold focus/hover states; selected multi-select chips no longer rely on the default red theme color.
- **Smooth scrolling and back-to-top**: a floating return-to-top control now animates the scroll position with a GSAP tween. A browser test confirms it reaches `scrollY = 0` after scrolling down.
- **Scroll progress**: a thin gold progress indicator tracks page movement without a scroll-plugin refresh loop. The floating back-to-top control sits above Streamlit Cloud's bottom-right Manage App overlay.
- **Streamlit rerun support**: a MutationObserver binds newly rendered widgets without duplicating handlers.
- **Reduced-motion and touch fallback**: non-essential pointer motion is disabled for touch devices and when the OS requests reduced motion.

## Pages and features

1. **Overview** — KPI summary, cancellation rate, reservation trends, and filtered insights.
2. **Booking Insights** — breakdowns by market segment, room type, meal plan, lead time, pricing, requests, repeat guests, parking, and monthly patterns.
3. **Model Performance** — Logistic Regression, Random Forest, and XGBoost comparison; confusion matrix; feature importance; threshold trade-offs.
4. **Prediction Center** — single-reservation prediction and CSV batch scoring.
5. **Data Explorer** — booking lookup, filtered table, dataset profile, and CSV export.
6. **About Project** — methods, model context, and limitations.

Global filters and page navigation are placed at the top. Exploration filters do not change saved test-set metrics.

## Run on Windows

Extract the complete ZIP and double-click `RUN_APP.bat`, or use PowerShell:

```powershell
py -3 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m streamlit run app.py
```

Open the local URL printed in the terminal (normally `http://localhost:8501`). Do not move `app.py` on its own; keep the assets, model, dataset, and results files alongside it.

## Deploy on Streamlit Community Cloud

Upload the entire project folder contents to the GitHub repository connected to Streamlit Cloud. Preserve `.streamlit/config.toml` and `assets/vendor/`. Commit and push, then check the application footer shows **V4** and the brand bar reports **GSAP 3.15.1 · MOTION ACTIVE**. If it reports fallback/error, inspect the browser console and check that `assets/vendor/gsap.min.js` exists in the deployed repository.

## Model and data invariants

- Dataset: `hotel_clean.csv` (36,238 cleaned records).
- Model: existing `model.joblib` Random Forest pipeline; V4 does not retrain or replace it.
- Saved evaluation: `results.json`; evaluation figures are retained as provided.
- Prediction feature order: the saved artifact's `features` sequence remains authoritative.
- The model was saved with **scikit-learn 1.9.1**; the dependency pin is retained.
- Batch scoring calculates available derived features only when source fields are present and checks for missing data before scoring.
- A probability is a model estimate, not certainty or a replacement for hotel policy and staff judgment.

## Vendor and source notes

- GSAP 3.15.1 is bundled under `assets/vendor/`. See `assets/vendor/GSAP_NOTICE.md` and https://gsap.com/standard-license.
- `PROJECT_MAP.md` documents the data flow, file dependencies, and implementation boundaries using a codebase-map approach inspired by Understand Anything.
- Lenses React was not added as a dependency because it is a separate React visualization application, not a Streamlit component library.
- UI/UX Pro Max design principles inform layout, typography, accessible motion, reduced-motion fallback, and chart choice.

## Validation

Validation completed for this V4 build:

- Python syntax check (`py_compile`) passed.
- Bundled GSAP script loaded in Chromium and reported `GSAP 3.15.1 · MOTION ACTIVE`.
- Desktop browser simulation confirmed cursor spotlight, custom cursor, tilt card, magnetic button binding, scroll reveal binding, and back-to-top returning to `scrollY = 0`.
- Mobile + reduced-motion simulation confirmed pointer effects are disabled and back-to-top still works.
- The source app retains the existing dataset, serialized model, and saved evaluation artifacts.

The full Streamlit server is not installed in the build runtime, so the hosted Streamlit page itself has not been rendered here. Deploy the ZIP to Streamlit Cloud and verify the visible motion status on the deployed page.
