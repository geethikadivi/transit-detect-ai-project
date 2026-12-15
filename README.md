# Transit Detect AI

**CPU-first public transit bus detection, Indian registration plate localization, multi-pass OCR with evidence-gated validation, offline audio announcements, SQLite history logging, and interactive Streamlit monitoring in Python 3.11.9.**

![Python](https://img.shields.io/badge/Python-3.11.9-3776AB?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.11.0.86-5C3EE8?logo=opencv&logoColor=white)
![YOLOv8](https://img.shields.io/badge/YOLOv8n-CPU%20Inference-00D4FF)
![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-1.32.0%20CPU-005CED)
![Streamlit](https://img.shields.io/badge/Streamlit-1.68.0-FF4B4B?logo=streamlit&logoColor=white)
![Tests](https://img.shields.io/badge/Pytest-92%20Passed-22C55E)
![CI](https://img.shields.io/badge/GitHub%20Actions-Windows%20%26%20Linux%20CI-2088FF?logo=githubactions&logoColor=white)
![Streamlit Cloud](https://img.shields.io/badge/Streamlit%20Cloud-Ready-FF4B4B?logo=streamlit&logoColor=white)

---

## Live Demo

- **Interactive Demo URL:** *Pending your Streamlit Community Cloud deployment (`https://<your-app-name>.streamlit.app`)*
- **What works in the live cloud demo:**
  - Interactive Navy/Cyan/White 6-page dashboard (`Overview`, `Live Detection`, `Upload Media`, `Detection History`, `Analytics & Performance`, `About & Workflow`).
  - Automatic SHA256-verified download & `@st.cache_resource` RAM caching of `yolov8n.pt` and `yolo-v9-t-384-license-plates-end2end.onnx` on first use.
  - Real CPU bus detection, plate localization, and Indian plate OCR on uploaded images, short uploaded videos (up to `35 MB` / `300` frames in Cloud mode), and **Browser Camera Snapshots** (`st.camera_input`).
  - **Browser Web Speech API** voice announcements (`window.speechSynthesis`) when audio is enabled & unmuted.
  - **Isolated per-visitor SQLite sessions** (ephemeral temporary storage so visitors never see each other's detections or private data).

> **Status & Scope:** All 10 development phases and cloud deployment readiness have been implemented and verified locally on Windows 11 CPU (Intel Core Ultra 7 155H, no CUDA). External USB cameras, physical IP camera streams, and live roadside bus-stop field deployments have **not** been physically tested due to hardware unavailability.

---

## Project Overview

Transit Detect AI is an end-to-end computer vision and edge-friendly transit monitoring system designed to detect approaching buses, localize license plates strictly inside bus bounding boxes, read single-line and two-line Indian registration plates without fabricating uncertain characters, announce validated buses offline, prevent duplicate announcements/records within a cooldown window, and present genuine telemetry in a web dashboard.

---

## Problem Statement

Commuters with visual impairments or waiting passengers at busy transit stops often struggle to identify approaching bus registration numbers quickly, while deploying cloud GPU OCR pipelines at small stops is costly and raises privacy concerns. Most generic ANPR demos fail on real Indian buses because:
- Full-resolution bus crops shrink small or painted commercial plates (`~120px` wide) when downscaled directly for single-pass plate detectors.
- Two-line painted commercial plates on older buses suffer foreshortening, blur, and visual character confusion (`O/0`, `I/1`, `B/8`, `S/5`, `Z/2`).
- Service boards (e.g., `LIMITDSTOP`), side advertisements, regional scripts, and repeated detections across consecutive video frames pollute alerts and logs unless filtered strictly.

Transit Detect AI addresses these challenges locally on CPU using a modular, privacy-first pipeline that rejects non-plates and low-confidence reads instead of guessing.

---

## Key Features

- **Multi-Source Video & Image Ingestion (`src/camera.py`):** Supports laptop webcams, camera index scanning, recorded video files, still images, external USB indices, and authorized RTSP/HTTP stream URLs with automatic URL credential masking (`***:***@`) in logs and SQLite history.
- **CPU-Optimized Bus Detection (`src/detector.py`):** Detects COCO `bus` (`class_id=5`) with Ultralytics `yolov8n.pt`, bounded PyTorch CPU threads, and pre-downscaling (`> 1280px`) exclusively for bus inference while keeping full-resolution crops for downstream plate detection and OCR.
- **Multi-Scale & Yellow Commercial Plate Fallback (`src/plate_detector.py`):** Runs fast single-pass `yolo-v9-t-384-license-plates-end2end.onnx` inference inside each bus ROI first, then triggers overlapping lower-band tiling, compact HSV yellow candidate crops verified strictly by ONNX, LAB CLAHE enhancement, and IoU NMS only when primary detection returns empty.
- **Adaptive Multi-Pass OCR & Evidence-Gated Indian Validation (`src/ocr_engine.py`, `src/validator.py`):** Uses `rapidocr-onnxruntime` (PaddleOCR PP-OCRv4 ONNX) with spatial ROI caching (`PlateOcrCache`), aspect/deskew/sharpening/contrast retries for two-line foreshortened commercial plates, multi-pass evidence corroboration for visual confusions (`O/0`, `I/1`, `B/8`, `S/5`, `Z/2`), strict non-zero Indian RTO/BH format validation, multi-frame consensus, and preservation of both original `raw_text` and validated `normalized_text`.
- **Duplicate Cooldown & Offline / Browser Audio (`src/duplicate_filter.py`, `src/audio.py`, `src/cloud_utils.py`):** Suppresses repeat events within a configurable cooldown window and speaks confirmed plates character-by-character (`"Bus K A 0 1 F A 1 7 6 2"`) offline on Windows 11 via `pyttsx3` SAPI5 or in the visitor's browser via the **Web Speech API** in Streamlit Community Cloud mode.
- **Privacy-Preserving SQLite History (`src/database.py`, `src/cloud_utils.py`):** Logs validated plates, timestamps, masked source metadata, and confidence scores using parameterized SQL queries in `data/transit_detect.db` locally—or in isolated per-visitor ephemeral session databases on Streamlit Cloud—without storing raw video frames or face data.
- **Interactive Streamlit Dashboard (`app.py`, `src/dashboard_utils.py`):** Navy/Cyan/White six-page UI (**Overview**, **Live Detection**, **Upload Media**, **Detection History**, **Analytics & Performance**, and **About & Workflow**) with Start/Stop lifecycle cleanup, search/date filters, record deletion, retention pruning, CSV export, and real FPS/latency metrics.

---

## Technology Stack

| Layer | Technology / Library | Purpose |
| --- | --- | --- |
| **Language & Runtime** | Python `3.11.9` (`venv`, Windows 64-bit) | Isolated CPU-first application runtime |
| **Video & Image Processing** | `opencv-python==4.11.0.86`, `numpy==2.2.6` | Camera capture, ROI cropping, CLAHE, deskew, sharpening, display fitting |
| **Bus Object Detection** | `ultralytics==8.4.238`, `torch==2.15.0+cpu`, `torchvision==0.29.2+cpu` | Pretrained YOLOv8n (`bus` class `5`) CPU inference |
| **Number Plate Localization** | `onnxruntime==1.32.0` (`CPUExecutionProvider`) | End-to-end YOLOv9-Tiny (`384x384`) plate detector inside bus ROIs |
| **OCR Engine** | `rapidocr-onnxruntime==1.4.4` (PP-OCRv4 ONNX) | CPU single-line and two-line plate text detection & recognition |
| **Offline Speech (TTS)** | `pyttsx3==2.99`, `pywin32==312`, `comtypes==1.5.0` | Non-blocking Windows SAPI5 spoken plate announcements |
| **Database & Analytics** | Python `sqlite3`, `pandas==2.3.3` | Local detection storage, parameterized queries, CSV export |
| **Web Dashboard** | `streamlit==1.68.0` | 6-page interactive monitoring UI & telemetry charts |
| **Testing & CI** | `pytest==9.2.0`, GitHub Actions (`windows-latest`) | 85 mocked automated tests, `pip check`, `py_compile` verification |

---

## System Architecture

```mermaid
flowchart LR
    A["Camera / Video / Image<br/>src/camera.py"] --> B["YOLOv8n Bus Detector<br/>src/detector.py"]
    B --> C["ONNX Plate Detector<br/>+ Multiscale/Yellow Fallback<br/>src/plate_detector.py"]
    C --> D["RapidOCR + Spatial Cache<br/>+ Adaptive Retries<br/>src/ocr_engine.py"]
    D --> E["Indian Format & Multi-Pass<br/>Evidence Validator<br/>src/validator.py"]
    E --> F["Cooldown Filter<br/>src/duplicate_filter.py"]
    F --> G["Offline SAPI5 Worker<br/>src/audio.py"]
    F --> H["SQLite Repository<br/>src/database.py"]
    G --> I["CLI (main.py) &<br/>Streamlit UI (app.py)"]
    H --> I
```

---

## Detection & Recognition Workflow

```mermaid
flowchart TD
    S["Read Input Frame<br/>(Webcam / Video / Image / Stream)"] --> B["Detect Bus ROIs (YOLOv8n CPU)"]
    B -->|No bus| Z["Display Telemetry Only"]
    B -->|Bus found| P["Primary Plate ONNX on Full Bus ROI"]
    P -->|Empty & large ROI| F["Fallback: Lower-Band Tiles + Yellow Crops + CLAHE -> ONNX + NMS"]
    P -->|Plates found| C["Check PlateOcrCache (Video Streams)"]
    F -->|Plates found| C
    F -->|None| Z
    C -->|Cache miss| O1["Pass 1 OCR: Upscale + CLAHE + Pad"]
    O1 -->|Valid & >= conf| V["Multi-Frame Consensus (Video) or Immediate (Image)"]
    O1 -->|Failed validation| O2["Retry: Aspect/Deskew -> Sharpen -> Gray Contrast"]
    O2 --> E["Evidence-Gated Validation (O/0, I/1, B/8, S/5, Z/2)"]
    E -->|Rejected ad / non-Indian / low conf| Z
    E -->|Validated| V
    V -->|Confirmed| D{"Within Cooldown Window?"}
    D -->|Yes| Z
    D -->|No| OUT["Queue Offline Speech (pyttsx3) + Insert Validated Plate & raw_text to SQLite"]
```

---

## Folder Structure

```text
Transit-Detect-AI/
├── .github/workflows/ci.yml   # Windows Python 3.11.9 CI pipeline (pip check, py_compile, pytest)
├── .streamlit/config.toml     # Navy / Cyan / White dark theme & headless defaults
├── models/
│   └── README.md              # Model download URLs, SHA256 hashes, ONNX specs & license details
├── screenshots/
│   └── README.md              # Portfolio screenshot capture checklist & privacy guidance
├── src/
│   ├── __init__.py
│   ├── audio.py               # Non-blocking pyttsx3 offline TTS worker & character-spelled speech
│   ├── camera.py              # OpenCV capture, source validation, URL masking & preview fitting
│   ├── cloud_utils.py         # Cloud mode detection, SHA256 weight caching, session DBs & Web Speech TTS
│   ├── dashboard_utils.py     # Shared pipeline runner, overview KPIs, analytics & CSV serializer
│   ├── database.py            # Parameterized SQLite persistence, search, date filter & pruning
│   ├── detector.py            # YOLOv8n bus detector wrapper & frame annotation
│   ├── duplicate_filter.py    # Thread-safe monotonic cooldown filter per normalized plate
│   ├── ocr_engine.py          # RapidOCR wrapper, alternative preprocessing retries & PlateOcrCache
│   ├── performance.py         # Real rolling FPS, per-stage latency tracker & video HUD overlay
│   ├── plate_detector.py      # ONNX YOLOv9 plate detector with multi-scale/yellow fallback & NMS
│   └── validator.py           # Indian RTO/BH format rules, evidence resolution & multi-frame tracker
├── tests/                     # 11 pytest suites (92 mocked unit & UI tests)
├── .env.example               # Environment variable template (copy to .env locally; never commit)
├── .gitignore                 # Excludes .venv, data/, DBs, media, weights, secrets, temp & images
├── app.py                     # 6-page Streamlit web dashboard (Windows local & Cloud Demo ready)
├── config.py                  # Centralized dataclasses & environment loading
├── main.py                    # Multi-phase CLI entry point & SQLite history CLI
├── packages.txt               # Linux Debian system libraries for OpenCV/ONNX on Streamlit Cloud
├── PROGRESS.md                # Phase-by-phase verified engineering & benchmark log
├── PROJECT_SPEC.md            # System architecture specification & phase roadmap
├── README.md
└── requirements.txt           # Pinned dependencies with win32 markers for cross-platform installs
```

---

## Installation Instructions (Windows CMD)

1. **Clone the repository and enter the project directory:**
   ```cmd
   git clone <your-repository-url>
   cd Transit-Detect-AI
   ```

2. **Create and verify a Python 3.11.9 virtual environment:**
   ```cmd
   py -3.11 -m venv .venv
   .venv\Scripts\python.exe --version
   ```
   Expected output: `Python 3.11.9`

3. **Install pinned dependencies inside `.venv` and verify integrity:**
   ```cmd
   .venv\Scripts\python.exe -m pip install --upgrade pip
   .venv\Scripts\python.exe -m pip install -r requirements.txt
   .venv\Scripts\python.exe -m pip check
   ```
   *(All packages run cleanly on CPU with `opencv-python==4.11.0.86` as the sole OpenCV package and `pandas==2.3.3` for Windows Application Control compatibility.)*

4. **Download local model weights into `models\`** (binary weights are excluded from Git via `.gitignore`; `models\` is tracked via [`models/README.md`](models/README.md)):
   ```cmd
   curl -L -o models\yolov8n.pt https://github.com/ultralytics/assets/releases/download/v8.2.0/yolov8n.pt
   curl -L -o models\yolo-v9-t-384-license-plates-end2end.onnx https://github.com/ankandrew/open-image-models/releases/download/assets/yolo-v9-t-384-license-plates-end2end.onnx
   ```
   Optional SHA256 checksum verification (`certutil` on Windows CMD):
   ```cmd
   certutil -hashfile models\yolov8n.pt SHA256
   certutil -hashfile models\yolo-v9-t-384-license-plates-end2end.onnx SHA256
   ```
   Expected hashes (from [`models/README.md`](models/README.md)):
   - `models\yolov8n.pt`: `f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36` (AGPL-3.0)
   - `models\yolo-v9-t-384-license-plates-end2end.onnx`: `888397b96d761c89db40bc9c305838e8652660f5e282c2cadebbe8d2951a77a8` (MIT License)

5. *(Optional)* Copy `.env.example` to `.env` for local overrides (never commit `.env`), and note that `data\transit_detect.db` is created automatically in gitignored `data\` on first detection run:
   ```cmd
   copy .env.example .env
   ```

---

## Usage Commands (Windows CMD)

> **Note:** Invoke tools via `.venv\Scripts\python.exe -m ...` on Windows 11 to avoid Windows Application Control blocking unsigned pip-generated `.exe` shims.

### Launch the Streamlit Web Dashboard
```cmd
.venv\Scripts\python.exe -m streamlit run app.py
```
Open `http://localhost:8501` in your browser to access **Overview**, **Live Detection**, **Upload Media**, **Detection History**, **Analytics & Performance**, and **About & Workflow**.

### Run the Full End-to-End CLI (`--announce`)
Press **`Q`** inside the preview window to stop and release the camera cleanly.
```cmd
:: Live laptop webcam (multi-frame confirmation, 30s cooldown, offline TTS + SQLite logging)
.venv\Scripts\python.exe main.py --announce --source 0

:: Still Indian bus test images
.venv\Scripts\python.exe main.py --announce --source data\indian_bus_mumbai.jpg
.venv\Scripts\python.exe main.py --announce --source data\indian_bus_bmtc_2014.jpg
.venv\Scripts\python.exe main.py --announce --source data\indian_bus_bmtc_big10.jpg
.venv\Scripts\python.exe main.py --announce --source data\indian_bus_ksrtc.jpg

:: Recorded video, mute toggle, or voice tuning
.venv\Scripts\python.exe main.py --announce --source data\london_bus_sample.webm --mute
.venv\Scripts\python.exe main.py --announce --source data\indian_bus_bmtc_2014.jpg --voice-rate 155 --voice-volume 0.9

:: External USB camera index or authorized RTSP stream (credentials masked automatically)
.venv\Scripts\python.exe main.py --announce --source 1
.venv\Scripts\python.exe main.py --announce --source "rtsp://username:password@192.168.1.50:554/stream1"
```

### Stage-by-Stage CLI Diagnostic Modes & SQLite History
```cmd
.venv\Scripts\python.exe main.py                                                          :: Camera preview only
.venv\Scripts\python.exe main.py --detect --source 0                                      :: Bus detection only
.venv\Scripts\python.exe main.py --detect-plates --source data\indian_bus_bmtc_2014.jpg   :: Bus + Plate ROI
.venv\Scripts\python.exe main.py --detect-ocr --source data\indian_bus_bmtc_2014.jpg      :: Bus + Plate + OCR
.venv\Scripts\python.exe main.py --history                                                :: Show stored detections
.venv\Scripts\python.exe main.py --history --search KA01 --date-from 2026-12-15           :: Filter records
.venv\Scripts\python.exe main.py --export-csv data\history_export.csv                     :: Export CSV
.venv\Scripts\python.exe main.py --delete-id 1                                            :: Delete single record
```

---

## Deploying to Streamlit Community Cloud

1. Push your repository to GitHub (ensuring `requirements.txt`, `packages.txt`, `.streamlit/config.toml`, `app.py`, and `src/cloud_utils.py` are committed, while `data/` and `models/*.pt` / `models/*.onnx` remain excluded via `.gitignore`).
2. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/) with your GitHub account and click **Create app** (**Deploy a public app from GitHub**).
3. Configure deployment settings:
   - **Repository:** `<your-github-username>/transit-detect-ai-project`
   - **Branch:** `main`
   - **Main file path:** `app.py`
   - **Advanced settings -> Python version:** **`3.11`**
4. Click **Deploy!**
   - `packages.txt` automatically installs `libgl1`, `libglib2.0-0`, and `libgomp1` for headless OpenCV and ONNX Runtime.
   - `requirements.txt` automatically skips Windows-only `comtypes` / `pywin32` / `pypiwin32` markers on Linux.
   - On first inference, `ensure_model_weights()` automatically downloads and SHA256-verifies `yolov8n.pt` and `yolo-v9-t-384-license-plates-end2end.onnx` from their official GitHub releases and caches them inside `@st.cache_resource`.
5. Once live, copy the `https://<your-app-name>.streamlit.app` URL into the **Live Demo** section above and your resume.

---

## Screenshots

See [`screenshots/README.md`](screenshots/README.md) for the list of 6 recommended portfolio screenshots to capture from your local dashboard/CLI and privacy steps to review before adding images.

---

## Testing Results & Measured CPU Performance

All automated checks and CPU measurements below were observed directly on **Intel Core Ultra 7 155H (CPU only, no CUDA)**.

### Automated Test Suite & Static Checks
```cmd
.venv\Scripts\python.exe -m pytest -v -W default
```
- **Test Results:** **`92 passed`** (observed locally on `.venv`), `0` failures, `0` skipped, `0` warnings across all 11 modules (`test_audio.py`, `test_camera.py`, `test_cloud_utils.py`, `test_dashboard_utils.py`, `test_database.py`, `test_detector.py`, `test_duplicate_filter.py`, `test_ocr_engine.py`, `test_performance.py`, `test_plate_detector.py`, `test_validator.py`). Hardware devices and weights are mocked so CI runs deterministically offline.
- **Syntax & Dependencies:** `py_compile` compiled all `26` Python files cleanly; `pip check` reported `No broken requirements found.`
- **GitHub Actions CI (`.github/workflows/ci.yml`):** Configured for both **`windows-latest`** (`Python 3.11.9`) and **`ubuntu-24.04`** (`Python 3.11` + `packages.txt`) running `pip install -r requirements.txt`, `pip check`, `py_compile`, and `pytest -v -W default` with `YOLO_CONFIG_DIR` isolated to runner temp.

### Measured Public Image Verification Results

| Public Test Image | Bus / Plate Status | Initial Raw OCR -> Validated Output | Measured Confidence / Notes |
| --- | --- | --- | --- |
| `indian_bus_bmtc_2014.jpg` | Bus + Plate detected (primary) | `'KA 01-FA-1762'` -> **`KA01FA1762`** | Bus `0.95`, Plate `0.80`, OCR **`0.937`** (`valid`, saved & announced) |
| `indian_bus_bmtc_big10.jpg` | Bus + Plate detected (primary) | `'KA-01FA-2281'` -> **`KA01FA2281`** | Bus `0.94`, Plate `0.84`, OCR **`0.978`** (`valid`, saved & announced) |
| `indian_bus_ksrtc.jpg` | 2 Buses + Plate detected (primary) | `'KL-15 4290'` -> **`KL154290`** | Bus `0.82`, Plate `0.86`, OCR **`0.997`** (`valid`; `"LIMITDSTOP"` service board rejected) |
| `indian_bus_mumbai.jpg` | 2 Buses + Front yellow plates (fallback) | `'MH-OI LA6269'` -> **`MH01LA6269`** | Bus `0.92`, Plate `0.67`, OCR **`0.861`** via `gray_contrast` pass; Devanagari `'网园'` & ad `'IYER'` rejected cleanly |
| `indian_bus_dtc_ac.jpg` | Bus + Plate detected (primary) | `'OL1P C9036'` -> *Rejected* | Min line OCR `0.67 < 0.70` (`rejected_low_confidence`; never guessed or stored) |

### Measured CPU Video Benchmarks (`1280x720`, CPU Only)

| Sample Video | Mode | Wall Time | Display FPS | Avg Bus (ms) | Avg Plate (ms) | Avg OCR (ms) | Validated Output |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `bmtc_clip_15.mp4` (`15` frames) | Phase 9 Optimized | **`1.75 s`** | **`10.08 FPS`** | `55.10` | `19.74` | `79.39` | `KA01FA1762` (from `0.53 FPS` baseline) |
| `london_bus_sample.webm` (`30` frames) | Phase 9 Baseline / Opt | `3.12 s` | **`9.95 FPS`** | `37.99` | `19.13` | `69.88` | `[]` (UK plates cleanly ignored) |
| `london_bus_sample.webm` (`30` frames) | Phase 10 Multi-Scale + Multi-Pass OCR | `~9.4 s` | **`3.19 FPS`** | `113.75` | `36.53` | `176.72` | `[]` (runs fallback on missed side frames) |

---

## Privacy, Security & Licensing

- **Privacy Rules:** No raw camera frames or cropped plates are saved by default; no facial recognition exists; `data/`, `*.db`, `.env`, `.streamlit/secrets.toml`, `scratch/`, raw media, and local weights are excluded by `.gitignore`. Embedded RTSP/HTTP credentials are masked before logging or SQLite storage.
- **Model & Media Attributions:**
  - `yolov8n.pt` ([Ultralytics v8.2.0](https://github.com/ultralytics/assets/releases/download/v8.2.0/yolov8n.pt)) — **AGPL-3.0** / Commercial (copyleft obligations apply to public distribution).
  - `yolo-v9-t-384-license-plates-end2end.onnx` ([ankandrew/open-image-models](https://github.com/ankandrew/open-image-models/releases/download/assets/yolo-v9-t-384-license-plates-end2end.onnx)) — **MIT License** (weights MIT; upstream does not redistribute raw training dataset).
  - Runtimes: `onnxruntime` (MIT), `rapidocr-onnxruntime` (Apache-2.0), `opencv-python` (Apache-2.0), `pyttsx3` (MPL-2.0), `streamlit` (Apache-2.0).
  - Wikimedia Commons test media (local gitignored `data/` only): *London United LTZ1129* by BestBottleEver (**CC BY 3.0**), BMTC & DTC buses by Ramesh NG (**CC BY-SA 2.0**), KSRTC bus by Outlander07 (**CC BY-SA 3.0**), Mumbai BEST bus by Andrew Thomas (**CC BY-SA 2.0**).

---

## Known Limitations

- **Untested Physical Field & Camera Hardware:** External USB cameras, physical RTSP/HTTP IP cameras, and live roadside bus-stop deployments have been verified via unit tests, mocked `cv2.VideoCapture` feeds, and error-path tests — **not** on physical USB/IP hardware or at live bus stops.
- **Streamlit Community Cloud Free-Tier Constraints:** On free-tier Linux containers, visitor SQLite history is stored per session in temporary storage (resetting on container restart), uploaded video clips are capped (`35 MB` / `300` frames in Cloud mode), browser voice relies on visitor browser Web Speech API support, and browser live input uses snapshot capture (`st.camera_input`). Continuous hardware `cv2.VideoCapture(0)` streaming requires running locally.
- **CPU Throughput vs. Difficult Plates:** Clear plates run fast on CPU (`~10.0 FPS` on `1280x720` video), whereas missed primary plate frames trigger multi-scale tiling and multi-pass OCR retries (`~3.19 FPS` on worst-case side-view `london_bus_sample.webm`, `~844 ms` OCR latency on foreshortened `indian_bus_mumbai.jpg`).
- **Extreme Oblique / Non-Latin Plates:** Heavily weathered/angled plates falling below the confidence floor (`indian_bus_dtc_ac.jpg` at `0.67`) and non-Latin scripts (Devanagari on `indian_bus_mumbai.jpg`) remain rejected per the zero-guessing policy.

---

## Future Enhancements

- OpenVINO / ONNX INT8 quantization or optional GPU acceleration for higher live multi-camera FPS.
- Physical testing and mounting/exposure calibration with outdoor USB and RTSP bus-stop cameras.
- Optional Indic/Devanagari secondary script recognition where dual-language front plates appear.
- Transit stop GTFS / route timetable integration to announce approaching route destinations alongside verified registration numbers.
