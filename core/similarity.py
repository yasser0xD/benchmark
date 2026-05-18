import numpy as np


def cosine_similarity(a, b):
    a, b = a.flatten(), b.flatten()
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / norm) if norm > 0 else 0.0


def match(score, threshold=0.5):
    return "MATCH" if score >= threshold else "NO MATCH"
