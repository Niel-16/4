# LUXE Hotel V4 — Project Map

This map follows the codebase-understanding approach from Understand Anything: identify project entry points, file roles, and the dependency/data-flow edges before changing implementation details. It is a lightweight human-readable map, not a generated Understand Anything knowledge graph.

## Project shape

| Node | Type | Role |
|---|---|---|
| `app.py` | Entry point / UI | Streamlit app, filters, pages, charts, predictions, interaction bootstrap |
| `hotel_clean.csv` | Dataset | Cleaned reservation records used by exploratory views |
| `model.joblib` | Model artifact | Trained preprocessing + Random Forest classifier pipeline |
| `results.json` | Evaluation artifact | Saved comparison metrics, confusion matrices, feature importance, thresholds |
| `assets/hotel_lobby_bg.webp` | Visual asset | Hotel-lobby ambience used by app and hero backgrounds |
| `assets/vendor/gsap.min.js` | Vendor library | GSAP animation core, bundled locally |
| `assets/vendor/GSAP_NOTICE.md` | License notice | GSAP provenance and license reference |
| `.streamlit/config.toml` | Config | Shared dark-navy / champagne-gold Streamlit theme |
| `requirements.txt` | Dependencies | Python runtime and UI libraries |

## Main data flow

```text
hotel_clean.csv ──load_data()──> df ──global filters──> filtered ──> Overview / Booking Insights / Data Explorer
model.joblib ────load_model()─> artifact ──> single prediction / batch scoring
results.json ────load_results()─> results ──> Model Performance / evaluation summary
assets/ ───────────────────────────────────> hotel visual theme + local GSAP runtime
```

## UI flow

`app.py` → `apply_theme()` → brand bar + sticky top navigation → global Control Deck → selected page renderer → footer → `install_interaction_layer()`

## Interaction flow

`st.html(..., unsafe_allow_javascript=True)` inserts trusted local JavaScript into the active Streamlit document. The V4 bootstrap targets `window` and `document` directly (not `window.parent`), loads local GSAP 3.15.1 once, attaches effects to current DOM nodes, and uses a `MutationObserver` to attach effects to nodes created during Streamlit reruns. Scroll progress uses a passive scroll listener instead of repeatedly calling a scroll-plugin refresh during DOM mutations; this prevents scroll restoration from interfering with back-to-top. The same active/fallback state is mirrored in the sticky navigation badge so it remains visible while the user scrolls.

## Important edges / invariants

- `filtered` drives exploratory visualizations and data export; it does not alter the saved test-set model metrics.
- `artifact["features"]` defines prediction input order. The saved model and probability calculation are preserved.
- `results.json` supplies the already-computed evaluation metrics; V4 does not silently retrain or replace the models.
- `model.joblib` was saved with scikit-learn 1.9.1; keep the exact version pin unless the model is explicitly re-exported and revalidated.
- GSAP core is vendored locally; the browser does not need to fetch animation code from a CDN. Pointer events use `quickTo` so mouse movement reuses tweens rather than creating a new animation for every event.
- If JavaScript is unavailable or motion is reduced, dashboard data and controls remain visible and usable.

## Why the uploaded tools are not all runtime dependencies

- **Understand Anything** is an AI coding-agent plugin for codebase analysis and knowledge graphs. ChatGPT cannot install that external plugin into its own runtime here, so this map applies its architecture-reading method without claiming the plugin itself is installed.
- **Lenses React** is a React-based data-visualization composition application (input → transform → output components) and is not a direct Streamlit package. Its data-provenance/component-composition idea is useful, but importing its 2016 React app would add an unrelated stack.
- **GSAP** is a framework-agnostic JavaScript animation library and is used locally for actual dashboard interactions.
- **UI/UX Pro Max** is used for design-system-first decisions, motion/accessibility rules, and chart guidance. Its stack catalogue does not include Streamlit, so Streamlit selectors and native widgets are handled specifically rather than pretending there is a native profile.
