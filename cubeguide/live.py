"""Nine-sticker contour detection and temporal capture gating for live frames."""
from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

from .colors import color_features
from .vision import FaceScan, ordered_corners, scan_face


@dataclass
class StickerGrid:
    squares: np.ndarray
    scan: FaceScan
    error: float


def detect_sticker_grid(rgb: np.ndarray) -> StickerGrid | None:
    """Require nine distinct, similarly sized quadrilaterals in a planar 3×3 grid."""
    if rgb.ndim != 3 or rgb.shape[2] != 3 or min(rgb.shape[:2]) < 120:
        return None
    h, w = rgb.shape[:2]
    value = np.max(rgb, axis=2).astype(np.uint8)
    edges = cv2.Canny(cv2.GaussianBlur(value, (3, 3), 0), 30, 95)
    for channel in cv2.split(rgb):
        edges |= cv2.Canny(cv2.GaussianBlur(channel, (3, 3), 0), 35, 110)
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if not max(80, h * w * .0008) < area < h * w * .09:
            continue
        perimeter = cv2.arcLength(contour, True)
        quad = cv2.approxPolyDP(contour, .035 * perimeter, True)
        if len(quad) != 4 or not cv2.isContourConvex(quad):
            continue
        quad = ordered_corners(quad)
        lengths = np.linalg.norm(quad - np.roll(quad, -1, axis=0), axis=1)
        if lengths.min() / max(1, lengths.max()) < .55:
            continue
        candidates.append((area, quad, quad.mean(axis=0)))
    candidates.sort(key=lambda c: c[0], reverse=True)
    unique = []
    for item in candidates:
        if not any(np.linalg.norm(item[2] - other[2]) < .28 * np.sqrt(min(item[0], other[0])) for other in unique):
            unique.append(item)
        if len(unique) >= 80:
            break
    if len(unique) < 9:
        return None
    points = np.array([item[2] for item in unique], np.float32)
    areas = np.array([item[0] for item in unique])
    plane_centers = np.array([[col + .5, row + .5] for row in range(3) for col in range(3)], np.float32)
    best = None
    for area, middle, _ in unique:
        transform = cv2.getPerspectiveTransform(middle, np.array([[1, 1], [2, 1], [2, 2], [1, 2]], np.float32))
        local = cv2.perspectiveTransform(points[None, ...], transform)[0]
        cells = np.rint((local - 1.5) / 1.12).astype(int) + 1
        expected = 1.5 + (cells - 1) * 1.12
        residual = np.linalg.norm(local - expected, axis=1)
        chosen = {}
        for i, (col, row) in enumerate(cells):
            if 0 <= col < 3 and 0 <= row < 3 and residual[i] < .28 and .4 < areas[i] / area < 2.3:
                slot = row * 3 + col
                if slot not in chosen or residual[i] < residual[chosen[slot]]:
                    chosen[slot] = i
        if len(chosen) != 9:
            continue
        indices = [chosen[i] for i in range(9)]
        centers = points[indices]
        homography, _ = cv2.findHomography(plane_centers, centers, 0)
        if homography is None:
            continue
        projected = cv2.perspectiveTransform(plane_centers[None, ...], homography)[0]
        error = float(np.linalg.norm(projected - centers, axis=1).mean() / np.sqrt(area))
        if error > .12:
            continue
        corners = cv2.perspectiveTransform(np.array([[[0, 0], [3, 0], [3, 3], [0, 3]]], np.float32), homography)[0]
        if corners[:, 0].min() < -5 or corners[:, 1].min() < -5 or corners[:, 0].max() > w + 5 or corners[:, 1].max() > h + 5:
            continue
        score = error + .015 * residual[indices].mean()
        if best is None or score < best[0]:
            best = (score, np.array([unique[i][1] for i in indices]), corners)
    if best is None:
        return None
    error, squares, corners = best
    scan = scan_face(rgb, corners=corners)
    # Geometry is returned separately from quality so the user can see why a
    # detected grid is not being saved. Never use the centered-square fallback.
    return StickerGrid(squares, scan, error)


class StableFaceTracker:
    """One bounded tracker per browser session; no background threads or global frames."""
    def __init__(self, hold_seconds: float = 1.25, min_frames: int = 5):
        self.hold_seconds = hold_seconds
        self.min_frames = min_frames
        self.target = None
        self.anchor = None
        self.started = None
        self.samples = deque(maxlen=8)

    def reset(self):
        self.anchor = None
        self.started = None
        self.samples.clear()

    def update(self, grid: StickerGrid | None, *, target: tuple, captured: dict, shape: tuple, now: float) -> tuple[dict, FaceScan | None]:
        if self.target != target:
            self.target = target
            self.reset()
        if grid is None:
            self.reset()
            return {"message": "Show all nine sticker squares. Keep the face square to the camera.", "progress": 0, "squares": []}, None
        h, w = shape[:2]
        squares = grid.squares / np.array([w, h])
        feedback = {"squares": squares.tolist(), "progress": 0, "message": "Grid found. Hold still…"}
        quality = [warning for warning in grid.scan.warnings if "blur" in warning or "glare" in warning or "dark" in warning]
        if not grid.scan.usable or quality:
            self.reset()
            feedback["message"] = quality[0] if quality else "Improve focus and lighting before scanning."
            return feedback, None
        current = color_features(grid.scan.samples)
        for face, scan in captured.items():
            if face != target[0] and np.linalg.norm(current[4] - color_features(scan.samples)[4]) < .14:
                self.reset()
                feedback["message"] = "This center was already scanned. Rotate to the next instructed face."
                return feedback, None
        pose = squares.mean(axis=1)
        moving = self.anchor is not None and np.linalg.norm(pose - self.anchor, axis=1).max() > .018
        changing = bool(self.samples) and np.linalg.norm(current - color_features(np.median(np.stack(self.samples), axis=0)), axis=1).mean() > .10
        if self.anchor is None or moving or changing:
            self.reset()
            self.anchor = pose.copy()
            self.started = now
        self.samples.append(grid.scan.samples.copy())
        elapsed = max(0, now - self.started)
        feedback["progress"] = float(min(1, elapsed / self.hold_seconds, len(self.samples) / self.min_frames))
        if elapsed < self.hold_seconds or len(self.samples) < self.min_frames:
            return feedback, None
        scan = grid.scan
        scan.samples = np.median(np.stack(self.samples), axis=0).astype(np.float32)
        feedback["message"] = "Face saved. Rotate the whole cube to the next instructed face."
        feedback["progress"] = 1
        self.reset()
        return feedback, scan
