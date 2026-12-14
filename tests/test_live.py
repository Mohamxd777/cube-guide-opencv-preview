import unittest

import cv2
import numpy as np

from cubeguide.colors import RGB, render_face
from cubeguide.live import StableFaceTracker, detect_sticker_grid


def frame(labels="URFDLBFUR"):
    image = np.full((480, 640, 3), 85, np.uint8)
    image[60:420, 140:500] = render_face(labels, size=360)
    return image


class LiveTests(unittest.TestCase):
    def test_rounded_stickers_wide_gaps_and_dim_camera(self):
        labels = "URFDLBFUR"
        image = np.full((480, 640, 3), 65, np.uint8)
        cv2.rectangle(image, (145, 65), (495, 415), (12, 12, 12), -1)
        for i, label in enumerate(labels):
            x, y = 160 + i % 3 * 110, 80 + i // 3 * 110
            color = tuple(int(v * .58) for v in RGB[label])
            cv2.rectangle(image, (x + 14, y), (x + 76, y + 90), color, -1)
            cv2.rectangle(image, (x, y + 14), (x + 90, y + 76), color, -1)
            for dx, dy in ((14, 14), (76, 14), (14, 76), (76, 76)):
                cv2.circle(image, (x + dx, y + dy), 14, color, -1)
        image = cv2.GaussianBlur(image, (5, 5), 1.1)
        ok, jpeg = cv2.imencode('.jpg', cv2.cvtColor(image, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 65])
        self.assertTrue(ok)
        image = cv2.cvtColor(cv2.imdecode(jpeg, 1), cv2.COLOR_BGR2RGB)
        grid = detect_sticker_grid(image)
        self.assertIsNotNone(grid)
        np.testing.assert_allclose(grid.scan.samples, np.array([RGB[f] for f in labels]) * .58, atol=8)

    def test_all_nine_borders_detected_and_sampled(self):
        grid = detect_sticker_grid(frame())
        self.assertIsNotNone(grid)
        self.assertEqual(grid.squares.shape, (9, 4, 2))
        np.testing.assert_allclose(grid.scan.samples, [RGB[f] for f in "URFDLBFUR"], atol=5)

    def test_eight_squares_are_not_a_face(self):
        image = frame()
        image[60:180, 140:260] = 85
        self.assertIsNone(detect_sticker_grid(image))

    def test_single_rectangle_is_not_a_grid(self):
        image = np.full((480, 640, 3), 85, np.uint8)
        cv2.rectangle(image, (140, 60), (500, 420), (240, 200, 40), -1)
        self.assertIsNone(detect_sticker_grid(image))

    def test_stability_requires_time_and_multiple_frames(self):
        grid = detect_sticker_grid(frame())
        tracker = StableFaceTracker()
        for i in range(5):
            _, capture = tracker.update(grid, target=("F", 0), captured={}, shape=frame().shape, now=i * .25)
            self.assertIsNone(capture)
        _, capture = tracker.update(grid, target=("F", 0), captured={}, shape=frame().shape, now=1.5)
        self.assertIsNotNone(capture)

    def test_already_captured_center_cannot_fill_next_face(self):
        grid = detect_sticker_grid(frame())
        tracker = StableFaceTracker()
        for i in range(8):
            feedback, capture = tracker.update(grid, target=("R", 1), captured={"F": grid.scan}, shape=frame().shape, now=i * .4)
            self.assertIsNone(capture)
            self.assertIn("already scanned", feedback["message"])

    def test_detection_loss_resets_stability(self):
        grid = detect_sticker_grid(frame())
        tracker = StableFaceTracker()
        tracker.update(grid, target=("F", 0), captured={}, shape=frame().shape, now=0)
        tracker.update(None, target=("F", 0), captured={}, shape=frame().shape, now=1)
        feedback, capture = tracker.update(grid, target=("F", 0), captured={}, shape=frame().shape, now=2)
        self.assertEqual(feedback["progress"], 0)
        self.assertIsNone(capture)

    def test_motion_restarts_the_hold(self):
        grid = detect_sticker_grid(frame())
        tracker = StableFaceTracker()
        for now in (0, .4, .8):
            tracker.update(grid, target=("F", 0), captured={}, shape=frame().shape, now=now)
        grid.squares = grid.squares + np.array([20, 0])
        feedback, capture = tracker.update(grid, target=("F", 0), captured={}, shape=frame().shape, now=1.4)
        self.assertEqual(feedback["progress"], 0)
        self.assertIsNone(capture)

    def test_glare_blocks_automatic_capture(self):
        grid = detect_sticker_grid(frame())
        grid.scan.warnings.append("Strong glare or clipping may hide sticker colors.")
        tracker = StableFaceTracker()
        for now in (0, .4, .8, 1.2, 1.6, 2):
            feedback, capture = tracker.update(grid, target=("F", 0), captured={}, shape=frame().shape, now=now)
            self.assertIsNone(capture)
            self.assertIn("glare", feedback["message"])

    def test_perspective_sticker_borders(self):
        labels = "URFDLBFUR"
        face = render_face(labels, size=360)
        image = np.full((600, 700, 3), 85, np.uint8)
        source = np.array([[0, 0], [359, 0], [359, 359], [0, 359]], np.float32)
        target = np.array([[170, 95], [525, 120], [500, 495], [135, 465]], np.float32)
        matrix = cv2.getPerspectiveTransform(source, target)
        warped = cv2.warpPerspective(face, matrix, (700, 600))
        mask = cv2.warpPerspective(np.full((360, 360), 255, np.uint8), matrix, (700, 600))
        image[mask > 0] = warped[mask > 0]
        grid = detect_sticker_grid(image)
        self.assertIsNotNone(grid)
        np.testing.assert_allclose(grid.scan.samples, [RGB[f] for f in labels], atol=5)


if __name__ == "__main__":
    unittest.main()
