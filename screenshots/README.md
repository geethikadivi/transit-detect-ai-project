# Portfolio Screenshots Guide

Place captured dashboard and CLI screenshots in this folder before preparing your public GitHub portfolio showcase.

> **Privacy & Git Notice:** Global image rules (`*.png`, `*.jpg`, `*.jpeg`) remain excluded in `.gitignore` so personal frames or unreviewed local captures are never uploaded accidentally. Review every screenshot carefully before staging explicitly (for example, `git add -f screenshots/overview.png`), and avoid showing real camera URLs, credentials, or private live detection records.

---

## Recommended Screenshots to Capture

1. **`screenshots/01_overview_dashboard.png`**
   - **Page:** Streamlit `Overview` tab (`python -m streamlit run app.py`)
   - **What to show:** Navy/Cyan/White theme, KPI summary cards (Total Detections, Unique Buses, Today's Detections, Average OCR Confidence), and clean database status.

2. **`screenshots/02_upload_detection_indian_bus.png`**
   - **Page:** Streamlit `Upload Media` tab
   - **What to show:** Side-by-side result after uploading a public sample (e.g., `data\indian_bus_bmtc_2014.jpg` or `data\indian_bus_mumbai.jpg`), showing cyan bus box, green plate box, recognized registration (`KA01FA1762` / `MH01LA6269`), OCR confidence score, and latency readout.

3. **`screenshots/03_live_detection_controls.png`**
   - **Page:** Streamlit `Live Detection` tab
   - **What to show:** Multi-source selector (`Laptop Webcam`, `External USB Camera`, `Authorized IP Stream (RTSP / HTTP)`, `Local Video File`), Start/Stop controls, Audio toggle, Frame Skip slider, and live FPS/latency metrics.

4. **`screenshots/04_detection_history_and_csv.png`**
   - **Page:** Streamlit `Detection History` tab
   - **What to show:** Search box, date range filter, source origin tag (`Uploaded Media` / `CLI / Sample Media`), table with `raw_text` vs. validated `registration_number`, and `Download CSV` control.

5. **`screenshots/05_analytics_and_performance.png`**
   - **Page:** Streamlit `Analytics & Performance` tab
   - **What to show:** Charts of detections by date, top recurring buses, source breakdown, and genuine measured inference timings (`Bus ms`, `Plate ms`, `OCR ms`, `Display FPS`).

6. **`screenshots/06_cli_pipeline_and_tests.png`**
   - **Window:** Windows CMD terminal + OpenCV preview (`main.py --announce`) or `pytest -v` output showing `85 passed`.
