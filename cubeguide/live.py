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


def sticker_candidates(rgb: np.ndarray) -> list:
    """Find rounded sticker borders using both edges and illumination-local masks."""
    if rgb.ndim != 3 or rgb.shape[2] != 3 or min(rgb.shape[:2]) < 120:
        return []
    h, w = rgb.shape[:2]
    value = np.max(rgb, axis=2).astype(np.uint8)
    edges = cv2.Canny(cv2.GaussianBlur(value, (3, 3), 0), 30, 95)
    for channel in cv2.split(rgb):
        edges |= cv2.Canny(cv2.GaussianBlur(channel, (3, 3), 0), 35, 110)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    local = cv2.createCLAHE(clipLimit=2, tileGridSize=(8, 8)).apply(gray)
    masks = [edges, cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))]
    for source in (value, local):
        masks.append(cv2.adaptiveThreshold(source, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 5))
    contours = []
    for mask in masks:
        found, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        contours.extend(found)
    candidates = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if not max(80, h * w * .0008) < area < h * w * .09:
            continue
        perimeter = cv2.arcLength(contour, True)
        quad = cv2.approxPolyDP(contour, .035 * perimeter, True)
        if len(quad) != 4 or not cv2.isContourConvex(quad) or cv2.contourArea(quad) / area < .94:
            # Rounded stickers often have 5–8 vertices, despite square borders.
            rectangle = cv2.minAreaRect(contour)
            rect_area = rectangle[1][0] * rectangle[1][1]
            if rect_area < 1 or area / rect_area < .78:
                continue
            quad = cv2.boxPoints(rectangle)
        quad = ordered_corners(quad)
        lengths = np.linalg.norm(quad - np.roll(quad, -1, axis=0), axis=1)
        if lengths.min() / max(1, lengths.max()) < .45:
            continue
        candidates.append((area, quad, quad.mean(axis=0)))
    candidates.sort(key=lambda c: c[0], reverse=True)
    unique = []
    for item in candidates:
        if not any(np.linalg.norm(item[2] - other[2]) < .28 * np.sqrt(min(item[0], other[0])) for other in unique):
            unique.append(item)
        if len(unique) >= 80:
            break
    return unique


def detect_sticker_grid(rgb: np.ndarray, candidates=None) -> StickerGrid | None:
    """Fit nine sticker borders, allowing variable plastic gaps and perspective."""
    h, w = rgb.shape[:2]
    unique = sticker_candidates(rgb) if candidates is None else candidates
    if len(unique) < 9:
        return None
    points = np.array([item[2] for item in unique], np.float32)
    areas = np.array([item[0] for item in unique])
    plane_centers = np.array([[col + .5, row + .5] for row in range(3) for col in range(3)], np.float32)
    best = None
    for area, middle, _ in unique:
        transform = cv2.getPerspectiveTransform(middle, np.array([[1, 1], [2, 1], [2, 2], [1, 2]], np.float32))
        local = cv2.perspectiveTransform(points[None, ...], transform)[0]
        # Infer sticker pitch from neighbors instead of assuming 12% gaps.
        delta = np.abs(local - 1.5)
        neighbors = delta[(delta > .85) & (delta < 1.85)]
        pitch = float(np.median(neighbors)) if len(neighbors) else 1.12
        cells = np.rint((local - 1.5) / pitch).astype(int) + 1
        expected = 1.5 + (cells - 1) * pitch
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
