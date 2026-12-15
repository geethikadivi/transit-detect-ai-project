# AGENTS.md – Developer & AI Coding Agent Instructions

This document defines mandatory rules for all development sessions on **Transit Detect AI**. Read `PROJECT_SPEC.md`, `AGENTS.md`, and `PROGRESS.md` at the start of every session before modifying any file.

---

## 1. Environment Management Rules

- **Python Version:** Use **Python 3.11.9** exclusively (`py -3.11`).
- **Virtual Environment:** Use standard Python `venv` at `.venv\` (`py -3.11 -m venv .venv`).
- **No Conda:** Never use Conda/Anaconda, and never modify or uninstall the existing Python 3.13.9 installation.
- **Explicit Executables:** Always invoke `.venv\Scripts\python.exe` and `.venv\Scripts\python.exe -m pip install <pkg>` (or `.venv\Scripts\pytest.exe`). Never install packages globally.
- **Terminal Compatibility:** Document and provide **Windows CMD-compatible** commands for the user.
- **Scope Boundary:** Work only inside the project root directory (`./`). Do not alter system security settings, firewall/policy settings, or global environment variables.

---

## 2. Dependency Installation Rules

- **Incremental Installs:** Install only packages required for the current phase. Do not pre-install future AI frameworks (e.g., no PyTorch/YOLO/OCR in Phase 1).
- **Pin Verified Versions:** After a phase's dependencies are installed and tested, pin tested versions in `requirements.txt`.
- **Single OpenCV Package:** Install **only** `opencv-python` (never `opencv-contrib-python` alongside it) to avoid `cv2` namespace collisions.
- **CPU PyTorch First:** When Phase 2 installs PyTorch, use the official CPU wheel index (`https://download.pytorch.org/whl/cpu`) unless an approved hardware optimization phase specifies otherwise.
- **OCR Engine Rule:** PaddleOCR is the primary OCR engine (Phase 4). Do not install both PaddleOCR and EasyOCR unnecessarily. If PaddleOCR causes unresolvable dependency conflicts, explain the root cause and obtain user approval before switching to EasyOCR.
- **Large Downloads:** Ask the user for approval before installing large AI packages or downloading model weights.

---

## 3. Coding Standards

- Write clean, modular, beginner-friendly Python code with meaningful names, concise docstrings, and comments explaining *why*, not *what*.
- Keep modules independent and testable; avoid circular imports.
- Use `pathlib.Path` for paths; never hardcode machine-specific absolute paths in application code.
- Centralize configurable thresholds, cooldowns, and paths in `config.py` / `.env` (with `.env.example` template).
- Use Python's `logging` module for runtime diagnostics and proper `try/except` error handling.
- Never leave unfinished stubs in completed features or silently swallow hardware/model errors.
- Verify package APIs against installed versions rather than assuming outdated syntax.
- **No Simulated Results:** Never fabricate bus detections, plate boxes, OCR text, accuracy percentages, FPS, or latency metrics.

---

## 4. Phase-Wise Development & Approval Rules

- Follow the numbered phases (0 through 11) strictly in order.
- Complete **only one phase at a time**. Do not create files or implement features for future phases prematurely.
- Wait for explicit user approval before moving to the next phase.
- **Explicit Approval Required For:**
  - Transitioning between phases.
  - Installing large AI packages or downloading model weights.
  - Selecting the number plate detection model approach in Phase 3.
  - Changing the technology stack (including switching from PaddleOCR to EasyOCR).
  - Deleting existing files or pushing/publishing code to GitHub.

---

## 5. Testing & Debugging Requirements

After implementing each phase or change:
1. Verify Python syntax (`py_compile`) and clean imports inside `.venv`.
2. Run all relevant automated tests (`pytest`) with hardware mocked only in unit/CI tests.
3. Perform required functional tests on real hardware when applicable (or instruct the user clearly on manual checks).
4. If any command fails: **stop**, report the exact command and error, explain the confirmed root cause (distinguishing facts from assumptions), propose a fix, and retest only after applying a focused fix. Do not brute-force retry failing commands or disable security features.
5. Update `PROGRESS.md` with verified results before concluding the phase.

---

## 6. Safety, Privacy & Licensing Rules

- Keep camera credentials, API keys, and secrets out of source code, logs, screenshots, and Git (`.env` and `data/` must stay in `.gitignore`).
- Do not save raw video frames or cropped plate images to disk by default.
- Do not implement facial recognition or collect unnecessary personal data.
- Verify and document licenses for all dependencies, pretrained weights, datasets, and sample videos before adding or publishing them. Account for Ultralytics **AGPL-3.0** copyleft obligations.
- Never claim a test passed, a feature works, or a metric was measured unless directly observed in tool output after the final edit.

---

## 7. Future Session Checklist

1. Read `PROJECT_SPEC.md`, `AGENTS.md`, and `PROGRESS.md`.
2. Confirm the active phase and any pending user approvals.
3. Verify `.venv\Scripts\python.exe --version` returns `Python 3.11.9`.
4. Implement only the current phase's scoped tasks, verify thoroughly, update `PROGRESS.md`, and present the end-of-phase report.
