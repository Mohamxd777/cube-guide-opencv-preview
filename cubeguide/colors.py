"""Whole-cube, center-anchored color assignment without a calibration screen."""
from dataclasses import dataclass

import cv2
import numpy as np

ORDER = "URFDLB"
NAMES = dict(zip(ORDER, ("white", "red", "green", "yellow", "orange", "blue")))
RGB = {"U": (244, 244, 234), "R": (223, 73, 64), "F": (67, 168, 121), "D": (244, 211, 77), "L": (239, 145, 71), "B": (80, 132, 217)}


def color_features(rgb: np.ndarray) -> np.ndarray:
    rgb = np.maximum(np.asarray(rgb, np.float32).reshape(-1, 3), 1)
    chroma = rgb / rgb.sum(axis=1, keepdims=True)
    # Brightness normalization preserves saturation, unlike histogram equalizing channels.
    normalized = np.clip(rgb / rgb.max(axis=1, keepdims=True) * 220, 0, 255).astype(np.uint8)
    lab = cv2.cvtColor(normalized.reshape(1, -1, 3), cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(float)
    return np.column_stack((chroma * 3, (lab[:, 1:] - 128) / 128))


def minimum_assignment(cost: np.ndarray) -> np.ndarray:
    """Hungarian assignment, using only NumPy and Python (no SciPy dependency)."""
    cost = np.asarray(cost, float)
    n, m = cost.shape
    if n != m or not np.isfinite(cost).all():
        raise ValueError("Assignment needs a finite square cost matrix.")
    u, v = np.zeros(n + 1), np.zeros(m + 1)
    p, way = np.zeros(m + 1, int), np.zeros(m + 1, int)
    for i in range(1, n + 1):
        p[0] = i
        j0, minimum, used = 0, np.full(m + 1, np.inf), np.zeros(m + 1, bool)
        while True:
            used[j0] = True
            i0, delta, j1 = p[j0], np.inf, 0
            for j in range(1, m + 1):
                if not used[j]:
                    current = cost[i0 - 1, j - 1] - u[i0] - v[j]
                    if current < minimum[j]:
                        minimum[j], way[j] = current, j0
                    if minimum[j] < delta:
                        delta, j1 = minimum[j], j
            for j in range(m + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minimum[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while j0:
            j1 = way[j0]
            p[j0], j0 = p[j1], j1
    result = np.empty(n, int)
    for j in range(1, m + 1):
        result[p[j] - 1] = j - 1
    return result


@dataclass
class ColorResult:
    facelets: str
    confidence: np.ndarray
    uncertain: list[int]
    warnings: list[str]


def classify_cube(scans: dict[str, np.ndarray]) -> ColorResult:
    if set(scans) != set(ORDER):
        raise ValueError("Scan all six faces before recognizing the cube.")
    samples = np.concatenate([np.asarray(scans[f], np.float32).reshape(9, 3) for f in ORDER])
    if not np.isfinite(samples).all() or samples.min() < 0 or samples.max() > 255:
        raise ValueError("Sticker samples must be finite RGB values from 0 to 255.")
    features = color_features(samples)
    centers = np.arange(6) * 9 + 4
    refs = features[centers]
    distance = np.linalg.norm(features[:, None] - refs[None, :], axis=2)
    movable = np.array([i for i in range(54) if i not in centers])
    slots = np.repeat(np.arange(6), 8)
    assignment = minimum_assignment(distance[movable][:, slots] ** 2)
    labels = np.empty(54, int)
    labels[centers] = np.arange(6)
    labels[movable] = slots[assignment]
    sorted_distance = np.sort(distance, axis=1)
    confidence = np.clip(1 - sorted_distance[:, 0] / np.maximum(sorted_distance[:, 1], 1e-6), 0, 1)
    mismatch = labels != distance.argmin(axis=1)
    confidence[mismatch] *= .2
    confidence[centers] = 1
    uncertain = [int(i) for i in movable if confidence[i] < .35 or distance[i, labels[i]] > .55]
    warnings = []
    separation = np.linalg.norm(refs[:, None] - refs[None, :], axis=2) + np.eye(6) * 100
    if separation.min() < .12:
        warnings.append("Two center colors look very similar. Retake those faces under steadier, more neutral light.")
    if mismatch.any():
        warnings.append("Some stickers needed color-count balancing. Review the flagged stickers; counts alone do not prove recognition is correct.")
    return ColorResult("".join(ORDER[i] for i in labels), confidence, uncertain, warnings)


def render_face(facelets: str, *, size: int = 240) -> np.ndarray:
    image = np.full((size, size, 3), (13, 17, 23), np.uint8)
    cell = size // 3
    for i, face in enumerate(facelets):
        x, y = i % 3 * cell, i // 3 * cell
        cv2.rectangle(image, (x + 4, y + 4), (x + cell - 4, y + cell - 4), RGB[face], -1)
        if i == 4:
            cv2.putText(image, face, (x + cell // 3, y + cell * 2 // 3), cv2.FONT_HERSHEY_SIMPLEX, .65, (8, 14, 32), 2, cv2.LINE_AA)
    return image
