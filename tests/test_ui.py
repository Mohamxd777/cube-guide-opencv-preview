import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest


class NativeAppTests(unittest.TestCase):
    def test_demo_review_and_reset(self):
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "streamlit_app.py"))
        app.run(timeout=30)
        self.assertFalse(app.exception)
        app.button[0].click().run(timeout=30)
        self.assertFalse(app.exception)
        self.assertEqual(app.session_state["workspace"], "Review")
        self.assertEqual(len(app.session_state["scans"]), 6)
        self.assertIsNotNone(app.session_state["recognition"])
        self.assertFalse(app.error)
        app.button[1].click().run(timeout=30)
        self.assertEqual(app.session_state["workspace"], "Scan")
        self.assertEqual(app.session_state["scans"], {})
        self.assertFalse(app.exception)


if __name__ == "__main__":
    unittest.main()
