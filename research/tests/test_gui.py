"""Regression: a failed rerun must not relabel an older result with a new threshold."""
import os
os.environ.setdefault("QT_QPA_PLATFORM","offscreen")
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
import unittest
from unittest.mock import patch
from PIL import Image
from PySide6.QtWidgets import QApplication
from PySide6.QtTest import QTest
from app import Window, PredictionWorker, configure_app

class FailureWorker(PredictionWorker):
    def run(self):
        self.failed.emit("simulated failure")

class GuiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.application = QApplication.instance() or QApplication([])
        configure_app(cls.application)

    def test_failed_rerun_preserves_previous_threshold(self):
        window = Window()
        window.input_image = Image.new("RGB",(100,100),"white")
        window.source = Path("example.png")
        window.pending_threshold = .35
        window.predicted(window.input_image,[],10.)
        window.slider.setValue(75)
        errors = []
        window.prediction_failed = errors.append
        with patch("app.PredictionWorker",FailureWorker):
            window.predict()
            for _ in range(100):
                QTest.qWait(10)
                if errors and not window.worker.isRunning() and window.save_button.isEnabled():
                    break
        self.assertEqual(errors,["simulated failure"])
        self.assertEqual(window.result_threshold,.35)
        self.assertIsNotNone(window.output_image)
        self.assertTrue(window.save_button.isEnabled())
        window.close()

if __name__=="__main__":
    unittest.main()
