# LUXE HOTEL V4 — Motion QA Report

## Browser simulation: desktop precision pointer

Tested the locally bundled GSAP 3.15.1 core in Chromium against a Streamlit-like DOM structure.

| Check | Result |
|---|---|
| GSAP runtime status | `GSAP 3.15.1 · MOTION ACTIVE` |
| Sticky navigation status badge | `GSAP ACTIVE` |
| Cursor spotlight | Created and follows pointer |
| Custom cursor ring/dot | Created and responds to pointer position |
| Tilt card | Non-zero rotationX/rotationY observed while pointer moves over KPI card |
| Magnetic button | Non-zero x/y transform observed while pointer moves over CTA |
| Back-to-top visibility | Appears after scrolling past threshold |
| Back-to-top action | Returns the document to `scrollY = 0` |
| Streamlit rerender rebinding | Dynamically inserted metric receives reveal and tilt bindings |
| Browser errors | None observed |

## Browser simulation: mobile + reduced motion

- Motion status changes to `GSAP 3.15.1 · ACCESSIBLE MODE`.
- Custom cursor, spotlight, and tilt effects are not installed.
- Back-to-top still returns the document to `scrollY = 0`.

## Project integrity

- Python syntax check passed.
- GSAP vendor JavaScript syntax check passed.
- `hotel_clean.csv`, `model.joblib`, and `results.json` SHA-256 hashes match the previous project version; no data or trained model was replaced.

## Scope limitation

The full Streamlit server was not launched in the build runtime. The tests above exercise the actual bundled GSAP bootstrap in Chromium using a representative Streamlit-like DOM; the hosted Streamlit page still needs a final deployment check. Confirm the sticky top badge shows `GSAP ACTIVE` after deployment.
