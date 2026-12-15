# Model Weights Directory

Model weight binaries are excluded from Git tracking (see `.gitignore`).

## Phase 2: Bus Detection (`yolov8n.pt`)

- **Model:** Ultralytics YOLOv8n (nano, pretrained on MS COCO, 80 classes; class ID `5` = `bus`)
- **Verified Official Source:** `https://github.com/ultralytics/assets/releases/download/v8.2.0/yolov8n.pt`
- **Verified File Size:** `6,549,796` bytes (~6.25 MiB)
- **Verified SHA256:** `f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36`
- **License:** **GNU Affero General Public License v3.0 (AGPL-3.0)** for open-source use, or Ultralytics Enterprise License for proprietary/commercial use.
- **Local Path:** `models/yolov8n.pt`

## Phase 3: Number Plate Detection (`yolo-v9-t-384-license-plates-end2end.onnx`)

- **Model:** `open-image-models` (`yolo-v9-t-384-license-plate-end2end`, YOLOv9-Tiny end-to-end ONNX)
- **Verified Official Source:** `https://github.com/ankandrew/open-image-models/releases/download/assets/yolo-v9-t-384-license-plates-end2end.onnx`
- **Verified File Size:** `7,771,218` bytes (~7.41 MiB)
- **Verified SHA256:** `888397b96d761c89db40bc9c305838e8652660f5e282c2cadebbe8d2951a77a8`
- **License:** **MIT License** (`ankandrew/open-image-models`; `onnxruntime` CPU runtime is also **MIT License**).
- **Dataset Licensing Note:** The upstream repository (`ankandrew/open-image-models`) notes that raw training dataset files are not publicly hosted/redistributed due to sourcing constraints, while the pretrained ONNX weights themselves are released under the **MIT License**.
- **Documented I/O Specification:**
  - **Input (`images`):** `[1, 3, 384, 384]`, `float32` RGB normalized to `[0.0, 1.0]`, letterboxed with `(114, 114, 114)` padding.
  - **Output (`output0`):** `['batch', 7]`, `float32` end-to-end NMS detections `[batch_idx, x1, y1, x2, y2, class_id, confidence]` in `384x384` letterboxed coordinates (class `0` = `License Plate`, default confidence threshold `0.25`).
- **Local Path:** `models/yolo-v9-t-384-license-plates-end2end.onnx`
