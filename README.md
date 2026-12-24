# Loop B: Target Person Recognition

Real-time person and face recognition pipeline for the **Autonomous Indoor Person Search Using JetBot** project. Takes a live RGB video stream (JetBot MJPEG, iPhone IP camera, or local webcam), detects people and faces, matches them against enrolled reference photos, and outputs a JSON recognition status for integration with Loop A's **Search Decision Module**.

## Pipeline Architecture
1. **Person & Face Detection:** YOLO11 (`yolo11s.pt`) for full-body detection + OpenCV YuNet for face detection
2. **Feature Extraction:** InsightFace (`buffalo_l` / ArcFace) for 512-d face embeddings + OSNet-AIN (`osnet_ain_x1_0`, MSMT17 weights) for 512-d full-body Re-ID embeddings
3. **Matching & Smoothing:** Face-priority cosine similarity matching with temporal confirmation (3 of 5 frames)

---

## 1. Environment Setup

Requires **Python 3.11+** and an NVIDIA GPU for real-time inference.

```bash
conda create -n loop_b python=3.11 -y
conda activate loop_b
```

### Install PyTorch and `onnxruntime-gpu` (match your CUDA version)
Check your installed PyTorch CUDA version:
```bash
python -c "import torch; print(torch.version.cuda)"
```

* **CUDA 12.8+:**
  ```bash
  pip install onnxruntime-gpu==1.26.0
  ```
* **CUDA 13.0+:**
  ```bash
  pip install "onnxruntime-gpu[cuda,cudnn]"
  ```

### Install Shared Dependencies & `torchreid`
```bash
pip install -r requirements.txt
pip install setuptools wheel cython
pip install --no-build-isolation git+[https://github.com/KaiyangZhou/deep-person-reid.git](https://github.com/KaiyangZhou/deep-person-reid.git)
```

---

## 2. Download Model Weights

Place downloaded weights in the `weights/` folder (`yolo11s.pt` and InsightFace `buffalo_l` download automatically on first run):

* **[OSNet-AIN x1.0 (MSMT17 Re-ID)](https://huggingface.co/kaiyangzhou/osnet/resolve/main/osnet_ain_x1_0_msmt17_256x128_amsgrad_ep50_lr0.0015_coslr_b64_fb10_softmax_labsmth_flip_jitter.pth?download=true)**

* **YuNet Face Detector:**
  Download [`face_detection_yunet_2023mar.onnx`](https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx) (or [`face_detection_yunet_2026may.onnx`](https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx) for OpenCV 5.x dynamic shapes) from [opencv/opencv_zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) and place it in `weights/`.

---

## 3. Enroll Target Reference Images

Create one subfolder per target person inside `target_refs/`:

```text
target_refs/
└── alice/
    ├── face_1.jpg   # 3–5 clear photos (front, slight angles, glasses on/off)
    ├── face_2.jpg
    ├── body_1.jpg   # 3–4 full-body photos wearing the current test outfit
    └── body_2.jpg
└── bob/
    ├── face_1.jpg
    ├── face_2.jpg
    ├── face_3.jpg
    ├── body_1.jpg
    └── body_2.jpg
```

Generate `target_embeddings.npz`:
```bash
python src/enroll.py
```

---

## 4. Run Live Recognition

Pass your camera stream URL (or `0` for a local webcam) using `--source`:

```bash
python src/recognize.py --source http://<JETSON_IP>:8080/video
```

Add `--headless` to disable the OpenCV preview window when running as a background service.

### Output Payload (JSON, stdout at 1 Hz)
```json
{
  "target_found": true,
  "target_name": "alice",
  "confidence": 0.724,
  "bbox_center_x": 0.512,
  "source": "face"
}
```
* `target_found`: `true` once confirmed in at least 3 of the last 5 frames
* `target_name`: matched folder name from `target_refs/`, or `null`
* `confidence`: cosine similarity score (`0.0–1.0`)
* `bbox_center_x`: normalized horizontal position of the person (`0.0` left edge, `1.0` right edge)
* `source`: `"face"`, `"body"`, or `"none"`