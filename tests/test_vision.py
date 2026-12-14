import unittest

import cv2
import numpy as np

from cubeguide.colors import ORDER, RGB, classify_cube, minimum_assignment, render_face
from cubeguide.solver import demo_state, solve_cube, validate_cube
from cubeguide.vision import decode_photo, scan_face
from cubeguide.workflow import demo_scans


class VisionTests(unittest.TestCase):
    def test_demo_round_trip(self):
        scans = demo_scans()
        result = classify_cube({f: scan.samples for f, scan in scans.items()})
        self.assertEqual(result.facelets, demo_state())
        self.assertEqual(result.uncertain, [])

    def test_lighting_and_exposure_variants(self):
        facelets = demo_state()
        rng = np.random.default_rng(7)
        for gains in ([1, 1, 1], [1.1, .9, .7], [.75, .95, 1.1]):
            scans = {}
            for i, f in enumerate(ORDER):
                samples = np.array([RGB[c] for c in facelets[i * 9:i * 9 + 9]], float)
                samples = samples * np.array(gains) * (.68 + i * .035)
                samples += rng.normal(0, 1.2, samples.shape)
                scans[f] = np.clip(samples, 0, 255)
            self.assertEqual(classify_cube(scans).facelets, facelets, gains)

    def test_perspective_detection_and_order(self):
        labels = "URFDLBFUR"
        face = render_face(labels, size=360)
        scene = np.full((600, 700, 3), 110, np.uint8)
        corners = np.array([[160, 90], [530, 125], [490, 495], [125, 455]], np.float32)
        source = np.array([[0, 0], [359, 0], [359, 359], [0, 359]], np.float32)
        transform = cv2.getPerspectiveTransform(source, corners)
        warped = cv2.warpPerspective(face, transform, (700, 600))
        mask = cv2.warpPerspective(np.full((360, 360), 255, np.uint8), transform, (700, 600))
        scene[mask > 0] = warped[mask > 0]
        scan = scan_face(scene)
        self.assertTrue(scan.detected)
        np.testing.assert_allclose(scan.samples, [RGB[f] for f in labels], atol=5)

    def test_dark_or_blank_frame_is_not_accepted(self):
        for level in (0, 120):
            result = scan_face(np.full((300, 300, 3), level, np.uint8))
            self.assertFalse(result.usable)
            self.assertTrue(result.warnings)

    def test_decode_and_reject_invalid_images(self):
        image = render_face("U" * 9)
        ok, encoded = cv2.imencode(".png", cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        self.assertTrue(ok)
        np.testing.assert_array_equal(decode_photo(encoded.tobytes()), image)
        with self.assertRaises(ValueError):
            decode_photo(b"not an image")

    def test_assignment_is_global_minimum(self):
        cost = np.array([[1, 2, 8], [1, 9, 8], [9, 8, 1]])
        assignment = minimum_assignment(cost)
        self.assertEqual(list(assignment), [1, 0, 2])

    def test_balancing_flags_ambiguous_input(self):
        scans = {f: scan.samples.copy() for f, scan in demo_scans().items()}
        scans["U"][0] = scans["R"][4]
        result = classify_cube(scans)
        for f in ORDER:
            self.assertEqual(result.facelets.count(f), 9)
        self.assertTrue(result.uncertain)

    def test_incomplete_scans_are_rejected(self):
        with self.assertRaises(ValueError):
            classify_cube({})


class SolverTests(unittest.TestCase):
    def test_invalid_piece_orientation_is_rejected(self):
        cube = list("".join(f * 9 for f in ORDER))
        cube[7], cube[19] = cube[19], cube[7]
        with self.assertRaises(ValueError):
            validate_cube("".join(cube))

    def test_python_solution_is_verified_end_to_end(self):
        result = solve_cube(demo_state())
        self.assertGreater(len(result["moves"]), 0)
        self.assertEqual(len(result["states"]), len(result["moves"]) + 1)
        self.assertTrue(validate_cube(result["states"][-1]).is_solved())

    def test_already_solved_skips_table_initialization(self):
        state = "".join(f * 9 for f in ORDER)
        self.assertEqual(solve_cube(state), {"moves": [], "states": [state]})


if __name__ == "__main__":
    unittest.main()
