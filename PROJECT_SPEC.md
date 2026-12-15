# Transit Detect AI – Project Specification

## 1. Project Objective & Problem Statement

### Problem Statement
Commuters and transit operators at busy bus stops often struggle to identify approaching buses quickly due to poor visibility, distance, glare, or multiple buses arriving simultaneously. Manually monitoring and logging bus arrivals is error-prone and impractical for continuous local analytics.

### Project Objective
Build **Transit Detect AI**, a real-time, CPU-friendly AI computer vision application for a bus-stop camera that:
1. Captures live or recorded video via OpenCV (webcam default; USB, video files, and authorized IP streams in later phases).
2. Detects buses using Ultralytics YOLOv8n.
3. Locates the registration number plate strictly within detected bus regions using a separately trained, verified plate detection model.
4. Extracts and normalizes registration text via OCR (PaddleOCR primary; EasyOCR approved fallback), validates patterns (Indian and general valid formats), and confirms across multiple frames.
5. Filters duplicate detections within a configurable cooldown window.
6. Announces confirmed registration numbers offline via `pyttsx3` using a non-blocking queue.
7. Stores confirmed events locally in SQLite without saving raw video or plate crops by default.
8. Displays live status, metrics, and searchable history in a professional Streamlit dashboard.

> **Scope Clarification:** Registration number recognition identifies the vehicle's license plate string, **not** the bus route number or destination, unless a separate verified feature is added later.

---

## 2. Hardware & Software Environment

| Component | Verified Specification |
| :--- | :--- |
| OS | Microsoft Windows 11 Home Single Language (10.0.26300, 64-bit) |
| Laptop / CPU | Lenovo 83CV, Intel Core Ultra 7 155H (16 cores, 22 logical processors) |
| Memory | 31.43 GB RAM (~32 GB) |
| GPU | Intel Arc Graphics (Driver 32.0.101.8132); **No NVIDIA CUDA** |
| Global Python | Existing Python 3.13.9 (Anaconda) — untouched |
| Project Python | Python 3.11.9 (`py -3.11`), `pip 24.0` |
| Version Control | Git 2.54.0.windows.1 |
| Virtual Environment | Standard `venv` at `.venv\` (no Conda) |
| Inference Mode | CPU-first (Intel OpenVINO / PyTorch XPU optional future work) |

---

## 3. Technology Stack

| Layer | Planned Technology | Notes / Compatibility Status |
| :--- | :--- | :--- |
| Language | Python 3.11.9 | Verified installed locally |
| Bus Detection | `ultralytics` (YOLOv8n) + CPU `torch`/`torchvision` | Documented compatible; verify in Phase 2 |
| Plate Detection | Separate trained plate detector (TBD in Phase 3) | Requires user approval of model source & license |
| Video / Image | `opencv-python` (single OpenCV package only) | Documented compatible; verify in Phase 1 |
| Primary OCR | `paddlepaddle` (CPU) + `paddleocr` | Documented compatible; watch `numpy`/OpenCV conflicts |
| Fallback OCR | `easyocr` | Only if PaddleOCR fails & user approves |
| Offline TTS | `pyttsx3` (+ `pywin32`, `comtypes` on Windows) | Requires dedicated background worker thread |
| Dashboard | `streamlit` | Session/cache management required to avoid reruns |
| Database | SQLite (`sqlite3` standard library) | Parameterized SQL, local storage only |
| Testing & CI | `pytest` + GitHub Actions | Mock hardware in CI; no webcam/GPU required |

---

## 4. System Architecture

```text
Camera / Video / Stream Input
        |
OpenCV Video Capture (src/camera.py)
        |
YOLOv8n Bus Detection (src/detector.py)
        |
Number Plate Detection inside Bus ROI (src/plate_detector.py)
        |
Plate Cropping & Preprocessing (src/ocr_engine.py / src/utils.py)
        |
OCR Recognition -> Normalization -> Validation -> Multi-frame Confirmation
        |
Duplicate Detection Filter with Cooldown (src/duplicate_filter.py)
        |
Non-blocking Audio Queue (src/audio.py) + SQLite Storage (src/database.py)
        |
Streamlit Dashboard (app.py)
```

---

## 5. Planned Folder Structure

Files and folders are created **only** when required by the active phase:

```text
Transit-Detect-AI/
├── PROJECT_SPEC.md, AGENTS.md, PROGRESS.md
├── README.md, requirements.txt, .gitignore, .env.example
├── app.py, main.py, config.py
├── src/
│   ├── __init__.py, camera.py, detector.py, plate_detector.py
│   ├── ocr_engine.py, validator.py, audio.py, database.py
│   ├── duplicate_filter.py, performance.py, utils.py
├── models/ (README.md + verified weights, gitignored if large)
├── data/ (local SQLite DB, gitignored)
├── assets/
├── tests/ (test_camera.py, test_validator.py, test_duplicate_filter.py, test_database.py, ...)
├── .github/workflows/ci.yml
└── .venv/ (gitignored)
```

---

## 6. Core Application Features

- **Camera Integration:** Default laptop webcam; later external USB, recorded video, and authorized IP streams; clean resource release and clear error states.
- **Bus & Plate Detection:** Real YOLOv8n inference for buses; separate approved plate detector applied only inside bus bounding boxes to ignore unrelated vehicles.
- **OCR & Validation:** Uppercase alphanumeric normalization, Indian registration pattern support plus valid format flexibility, confidence scoring, multi-frame consensus, zero character guessing/fabrication.
- **Audio & Deduplication:** Non-blocking `pyttsx3` queue speaking confirmed plates clearly; normalized cooldown filter preventing repeated announcements and DB spam while supporting multiple buses.
- **Local SQLite & Dashboard:** Parameterized SQLite storage with search, date filter, delete, CSV export, and configurable retention; Navy/Cyan/White Streamlit UI showing live feed, metrics, history, and settings.

---

## 7. Development Phases

| Phase | Scope | Gate |
| :--- | :--- | :--- |
| **0** | Environment inspection, compatibility check, planning files | Approval before Phase 1 |
| **1** | Create `.venv`, install Phase 1 deps, webcam test (`Q` to quit), tests | Manual webcam + test approval |
| **2** | YOLOv8n bus detection (CPU PyTorch + Ultralytics) | Verified detection + approval |
| **3** | Evaluate & get approval on plate weights; implement plate localization | User model choice + verification |
| **4** | OCR engine, preprocessing, validation, multi-frame confirmation | Verified OCR + unit tests |
| **5** | Offline `pyttsx3` background audio worker, controls & duplicate cooldown filter | Verified audio, cooldown & unit tests |
| **6** | SQLite database CRUD, search/filtering, duplicate guard, CSV export, retention | Verified DB & regression tests |
| **7** | Streamlit dashboard (Navy/Cyan/White, cached resources) | Verified UI integration |
| **8** | Full integration (USB cam, recorded video, authorized IP streams) | End-to-end verification |
| **9** | Functional testing, error handling, laptop benchmarking & optimization | Genuine measured metrics |
| **10** | GitHub Actions CI, complete `README.md`, portfolio readiness | Approval before GitHub push |

---

## 8. Testing & Performance Strategy

- **Automated Tests (`pytest`):** Unit tests for validation/normalization, duplicate filter, database operations, config handling, and camera error paths (hardware mocked in CI).
- **Functional Hardware Tests:** Explicit manual verification checklist on the developer laptop for webcam, audio, and recorded/live feeds.
- **Performance Measurement:** Measure actual display FPS vs. AI inference FPS, per-stage latency (bus detection, plate detection, OCR, end-to-end) on this Intel Core Ultra 7 155H CPU. Optimization levers: frame resizing, configurable frame skipping, model caching, ROI cropping, avoiding redundant OCR. Targets like 25+ FPS / <200 ms are aspirational, not guaranteed on CPU.

---

## 9. Privacy, Security & Licensing

- **Privacy & Security:** Authorize all camera/IP streams before use; no facial recognition; no raw video or plate image saving by default; keep DB local; provide record deletion and retention; keep credentials out of code/logs/Git (`.env` gitignored).
- **Licensing:**
  - `ultralytics` (YOLOv8) is dual-licensed: **AGPL-3.0** (requires full project source disclosure under AGPL-3.0 if distributed or run as a network service) or paid Enterprise License.
  - Verify licenses of all Python dependencies, plate weights, datasets, and test media before inclusion or publication. Do not redistribute incompatible or unlicensed weights.

---

## 10. Known Limitations & Future Improvements

- **Limitations:** CPU-only inference speed constraints; OCR accuracy drops under motion blur, poor lighting, oblique angles, dirty/damaged plates, or low resolution; Windows SAPI5 voices vary by OS installation.
- **Future Improvements:** Intel OpenVINO or PyTorch XPU acceleration for Intel Arc Graphics; bus route/destination integration via verified transit feeds; multi-camera support.
