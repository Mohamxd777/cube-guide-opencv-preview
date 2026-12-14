"""Face localization and robust sticker sampling. Input/output images are RGB."""
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class FaceScan:
    samples: np.ndarray
    warped: np.ndarray
    overlay: np.ndarray
    corners: np.ndarray
    detected: bool
    warnings: list[str]
    usable: bool


def decode_photo(data: bytes) -> np.ndarray:
    if not data or len(data) > 15_000_000:
        raise ValueError("Choose a JPEG or PNG smaller than 15 MB.")
    bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("This file is not a readable image.")
    h, w = bgr.shape[:2]
    if min(h, w) < 120:
        raise ValueError("The photo is too small. Use at least 120 × 120 pixels.")
    if max(h, w) > 1600:
        bgr = cv2.resize(bgr, (round(w * 1600 / max(h, w)), round(h * 1600 / max(h, w))))
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def ordered_corners(points: np.ndarray) -> np.ndarray:
    points = np.asarray(points, np.float32).reshape(4, 2)
    ordered = points[np.argsort(np.arctan2(*(points - points.mean(axis=0))[:, ::-1].T))]
    # Image coordinates: start top-left, then top-right, bottom-right, bottom-left.
    ordered = np.roll(ordered, -int(np.argmin(ordered.sum(axis=1))), axis=0)
    a, b = ordered[1] - ordered[0], ordered[2] - ordered[1]
    if a[0] * b[1] - a[1] * b[0] < 0:
        ordered = ordered[[0, 3, 2, 1]]
    return ordered.astype(np.float32)


def locate_face(rgb: np.ndarray) -> np.ndarray | None:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 35, 110)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    h, w = gray.shape
    best, best_score = None, 0.0
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < h * w * .07 or area > h * w * .95:
            continue
        quad = cv2.approxPolyDP(contour, .025 * cv2.arcLength(contour, True), True)
        if len(quad) != 4 or not cv2.isContourConvex(quad):
            continue
        points = ordered_corners(quad)
        lengths = np.linalg.norm(points - np.roll(points, -1, axis=0), axis=1)
        if lengths.min() / lengths.max() < .48:
            continue
        center_distance = np.linalg.norm((points.mean(axis=0) - [w / 2, h / 2]) / [w, h])
        score = area * (1 - min(.8, center_distance))
        if score > best_score:
            best, best_score = points, score
    return best


def scan_face(rgb: np.ndarray, *, auto: bool = True, crop_fraction: float = .72, corners: np.ndarray | None = None) -> FaceScan:
    if rgb.ndim != 3 or rgb.shape[2] != 3 or min(rgb.shape[:2]) < 120:
        raise ValueError("Use an RGB photo at least 120 pixels wide and high.")
    if not .3 <= crop_fraction <= .95:
        raise ValueError("Crop size must be between 30% and 95%.")
    corners = ordered_corners(corners) if corners is not None else (locate_face(rgb) if auto else None)
    detected = corners is not None
    warnings = []
    if corners is None:
        h, w = rgb.shape[:2]
        side = min(h, w) * crop_fraction
        x, y = (w - side) / 2, (h - side) / 2
        corners = np.array([[x, y], [x + side, y], [x + side, y + side], [x, y + side]], np.float32)
        if auto:
            warnings.append("No reliable face outline found. Centered-square fallback is shown; align it with the full face or retake.")
    matrix = cv2.getPerspectiveTransform(corners, np.array([[0, 0], [299, 0], [299, 299], [0, 299]], np.float32))
    warped = cv2.warpPerspective(rgb, matrix, (300, 300))
    samples = []
    for row in range(3):
        for col in range(3):
            patch = warped[row * 100 + 29:row * 100 + 71, col * 100 + 29:col * 100 + 71]
            pixels = patch.reshape(-1, 3)
            # Reject specular highlights and dark grid edges before taking a median.
            hsv = cv2.cvtColor(pixels.reshape(1, -1, 3), cv2.COLOR_RGB2HSV).reshape(-1, 3)
            mask = (hsv[:, 2] >= 22) & ~((hsv[:, 2] >= 252) & (hsv[:, 1] < 20))
            if mask.sum() > len(pixels) * .3:
                pixels = pixels[mask]
            samples.append(np.median(pixels, axis=0))
    gray = cv2.cvtColor(warped, cv2.COLOR_RGB2GRAY)
    usable = True
    if np.median(gray) < 22:
        warnings.append("The face is too dark to read. Increase the light and retake.")
        usable = False
    if gray.std() < 4:
        warnings.append("No sticker/grid detail is visible. Show the entire cube face and retake.")
        usable = False
    if cv2.Laplacian(gray, cv2.CV_64F).var() < 35:
        warnings.append("The face looks blurred. Hold still and check camera focus.")
    if np.mean(np.all(warped >= 250, axis=2)) > .15:
        warnings.append("Strong glare or clipping may hide sticker colors. Move the light or tilt slightly.")
    overlay = rgb.copy()
    cv2.polylines(overlay, [corners.astype(np.int32)], True, (100, 231, 237), 3)
    inverse = cv2.getPerspectiveTransform(np.array([[0, 0], [299, 0], [299, 299], [0, 299]], np.float32), corners)
    for i in range(9):
        p = np.array([[[50 + i % 3 * 100, 50 + i // 3 * 100]]], np.float32)
        point = tuple(cv2.perspectiveTransform(p, inverse)[0, 0].astype(int))
        cv2.circle(overlay, point, 5, (174, 156, 255), -1)
    return FaceScan(np.array(samples, np.float32), warped, overlay, corners, detected, warnings, usable)
