import os
import time
import onnxruntime as ort


EMBEDDING_DIMS = {"mobilefacenet": 128, "facenet": 128, "arcface": 512}
INPUT_SIZES = {"mobilefacenet": (112, 112), "facenet": (160, 160), "arcface": (112, 112)}


class ModelManager:
    def __init__(self, models_dir="models"):
        self._dir = models_dir
        self._sessions = {}
        self._sizes = {}

    def load(self, name):
        if name in self._sessions:
            return self._sessions[name], None

        path = os.path.join(self._dir, f"{name}.onnx")
        if not os.path.exists(path):
            return None, f"Model not found: {name}.onnx"

        try:
            session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
            self._sessions[name] = session
            self._sizes[name] = os.path.getsize(path)
            return session, None
        except Exception as e:
            return None, f"Failed to load {name}: {e}"

    def infer(self, session, tensor):
        t0 = time.perf_counter()
        output = session.run(None, {session.get_inputs()[0].name: tensor})[0]
        return output, (time.perf_counter() - t0) * 1000

    def get_embedding_dim(self, name):
        return EMBEDDING_DIMS.get(name, 0)

    def get_model_size(self, name):
        return self._sizes.get(name)

    def list_available(self):
        return list(EMBEDDING_DIMS.keys())
