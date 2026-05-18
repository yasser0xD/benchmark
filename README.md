# 🧠 Face Recognition Benchmark Tool

A lightweight, local web application for benchmarking face recognition models. Upload two face images and compare them across multiple ONNX-based models — measuring similarity score, inference time, embedding dimensions, and estimated FPS.

---

## ✨ Features

- **Multi-model support** — ArcFace, FaceNet, MobileFaceNet
- **Real-time benchmarking** — similarity score, inference time, preprocessing time, FPS estimate
- **Face detection** — automatic face crop before embedding
- **Clean web UI** — upload images and view results instantly in the browser
- **ONNX Runtime** — fast CPU inference, no GPU required

---

## 🗂️ Project Structure

```
benchmark/
├── app.py                  # Flask entry point & API routes
├── requirements.txt        # Python dependencies
├── core/
│   ├── detector.py         # Face detection (BlazeFace / TFLite)
│   ├── model_manager.py    # ONNX model loading & inference
│   ├── preprocess.py       # Image preprocessing pipeline
│   └── similarity.py       # Cosine similarity & match decision
├── models/                 # ⚠️ Place model files here (not tracked by git)
│   ├── arcface.onnx
│   ├── facenet.onnx
│   ├── mobilefacenet.onnx
│   └── blaze_face_short_range.tflite
├── frontend/
│   ├── static/             # CSS, JS, assets
│   └── templates/          # Jinja2 HTML templates
└── uploads/                # Temp upload dir (auto-created, not tracked)
```

---

## ⚙️ Setup

### 1. Clone the repository

```bash
git clone https://github.com/yasser0xd/benchmark.git
cd benchmark
```

### 2. Create a virtual environment

```bash
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Linux / macOS
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Download model files

> ⚠️ Model files are **not included** in this repository due to their large size.

Place the following files inside the `models/` directory:

| File | Size | Source |
|------|------|--------|
| `mobilefacenet.onnx` | ~1 MB | [onnx model zoo / insightface] |
| `arcface.onnx` | ~130 MB | [InsightFace](https://github.com/deepinsight/insightface) |
| `facenet.onnx` | ~87 MB | [FaceNet ONNX] |
| `blaze_face_short_range.tflite` | ~224 KB | [MediaPipe](https://developers.google.com/mediapipe) |

### 5. Run the app

```bash
python app.py
```

Open your browser at: **http://localhost:5000**

---

## 🚀 API

### `POST /api/benchmark`

**Form data:**

| Field | Type | Description |
|-------|------|-------------|
| `reference_image` | file | First face image (PNG/JPG) |
| `test_image` | file | Second face image (PNG/JPG) |
| `model` | string | Model name: `mobilefacenet`, `arcface`, `facenet` |

**Response:**

```json
{
  "success": true,
  "results": {
    "similarity_score": 0.8732,
    "inference_time_ms": 12.4,
    "preprocessing_ms": 3.1,
    "total_time_ms": 15.5,
    "embedding_dimension": 128,
    "model_size_bytes": 1029254,
    "estimated_fps": 80.6,
    "decision": "MATCH"
  }
}
```

---

## 🧰 Dependencies

```
flask >= 3.0.0
opencv-python >= 4.9.0
numpy >= 1.26.0
onnxruntime >= 1.17.0
werkzeug >= 3.0.0
```

---

## 📄 License

MIT License © [yasser0xd](https://github.com/yasser0xd)
