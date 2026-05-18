import os
import cv2
import numpy as np
from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename

from core.detector import FaceDetector
from core.model_manager import ModelManager
from core.preprocess import preprocess_for_model
from core.similarity import cosine_similarity, match

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024
app.config["UPLOAD_FOLDER"] = "uploads"

_detector = FaceDetector()
_model_manager = ModelManager(models_dir="models")
os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/benchmark", methods=["POST"])
def benchmark():
    if "reference_image" not in request.files or "test_image" not in request.files:
        return jsonify({"success": False, "error": "Both images are required"}), 400

    ref_file = request.files["reference_image"]
    test_file = request.files["test_image"]
    model_name = request.form.get("model", "mobilefacenet")

    if not ref_file.filename or not test_file.filename:
        return jsonify({"success": False, "error": "Select both images"}), 400

    ext = ref_file.filename.rsplit(".", 1)[-1].lower()
    if ext not in {"png", "jpg", "jpeg"}:
        return jsonify({"success": False, "error": "Only PNG, JPG allowed"}), 400

    ref_path = os.path.join(app.config["UPLOAD_FOLDER"], secure_filename(ref_file.filename))
    test_path = os.path.join(app.config["UPLOAD_FOLDER"], secure_filename(test_file.filename))

    ref_file.save(ref_path)
    test_file.save(test_path)

    try:
        ref_img = cv2.imread(ref_path)
        test_img = cv2.imread(test_path)

        if ref_img is None or test_img is None:
            return jsonify({"success": False, "error": "Could not read images"}), 400

        ref_emb, ref_prep_ms, ref_inf_ms, err = _process(ref_img, model_name)
        if err:
            return jsonify({"success": False, "error": err}), 400

        test_emb, test_prep_ms, test_inf_ms, err = _process(test_img, model_name)
        if err:
            return jsonify({"success": False, "error": err}), 400

        score = cosine_similarity(ref_emb, test_emb)
        avg_prep = (ref_prep_ms + test_prep_ms) / 2
        avg_inf = (ref_inf_ms + test_inf_ms) / 2

        return jsonify({
            "success": True,
            "results": {
                "similarity_score": round(score, 4),
                "inference_time_ms": round(avg_inf, 2),
                "embedding_dimension": _model_manager.get_embedding_dim(model_name),
                "model_size_bytes": _model_manager.get_model_size(model_name) or 0,
                "estimated_fps": round(1000 / avg_inf, 1) if avg_inf > 0 else 0,
                "decision": match(score),
                "preprocessing_ms": round(avg_prep, 2),
                "total_time_ms": round(avg_prep + avg_inf, 2),
            }
        })
    finally:
        if os.path.exists(ref_path):
            os.remove(ref_path)
        if os.path.exists(test_path):
            os.remove(test_path)


def _process(image, model_name):
    face = _detector.detect(image)
    if face is None:
        return None, None, None, "No face detected"

    tensor, prep_ms = preprocess_for_model(face, model_name)

    session, err = _model_manager.load(model_name)
    if err:
        return None, None, None, err

    embedding, inf_ms = _model_manager.infer(session, tensor)
    return embedding, prep_ms, inf_ms, None


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
