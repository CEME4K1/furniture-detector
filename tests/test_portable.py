import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import numpy as np
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from portable import PortableDetector, suppress
from detector import save_result


class PortableTests(unittest.TestCase):
    def test_suppression_respects_classes(self):
        boxes = np.array([[0, 0, 50, 50]] * 3)
        self.assertEqual(list(suppress(boxes, np.array([.7, .9, .8]), np.array([0, 0, 1]))), [1, 2])

    def test_white_image(self):
        detector = PortableDetector()
        image = Image.new("RGB", (640, 480), "white")
        output, objects, elapsed = detector.predict(image)
        self.assertEqual(output.size, image.size)
        self.assertFalse(objects)
        with TemporaryDirectory() as folder:
            target = Path(folder) / "output.png"
            save_result(output, objects, target, source=Path(folder)/"photo.jpg",
                        confidence=.35, elapsed_ms=elapsed)
            result = json.loads(target.with_suffix('.json').read_text(encoding="utf-8"))
            self.assertEqual(result["source"], "photo.jpg")
            self.assertEqual(result["model"], "control.onnx")

    def test_threshold(self):
        with self.assertRaises(ValueError):
            PortableDetector().predict(None, .99)
