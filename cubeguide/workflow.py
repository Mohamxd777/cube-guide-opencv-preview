"""Shared holding instructions and deterministic demo scan generation."""
import numpy as np

from .colors import ORDER, render_face
from .solver import demo_state
from .vision import scan_face

SCAN_ORDER = ["F", "R", "B", "L", "U", "D"]
INSTRUCTIONS = {
    "F": ("green", "white", "Start with green facing the camera and white pointing up."),
    "R": ("red", "white", "Rotate the whole cube to bring red toward the camera. Keep white pointing up."),
    "B": ("blue", "white", "Rotate the whole cube until blue faces the camera. Keep white pointing up."),
    "L": ("orange", "white", "Rotate the whole cube until orange faces the camera. Keep white pointing up."),
    "U": ("white", "blue", "Return to green forward and white up, then tilt the cube toward the camera until white faces it. Blue should point upward."),
    "D": ("yellow", "green", "Return to green forward and white up, then tilt away until yellow faces the camera. Green should point upward."),
}


def demo_scans() -> dict:
    facelets = demo_state()
    scans = {}
    for i, f in enumerate(ORDER):
        rgb = render_face(facelets[i * 9:i * 9 + 9], size=360)
        scans[f] = scan_face(np.asarray(rgb), auto=False, crop_fraction=.95)
    return scans
