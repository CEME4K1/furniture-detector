from pathlib import Path
import numpy as np
from PIL import Image
from common import BEST, NAMES, RUSSIAN
from detector import annotate
import time


def suppress(boxes, scores, classes):
    order = scores.argsort()[::-1]
    areas = np.prod(boxes[:, 2:] - boxes[:, :2], axis=1)
    while len(order):
        i, rest = order[0], order[1:]
        yield i
        lo = np.maximum(boxes[i, :2], boxes[rest, :2])
        hi = np.minimum(boxes[i, 2:], boxes[rest, 2:])
        intersection = np.prod(np.maximum(hi - lo, 0), axis=1)
        union = areas[i] + areas[rest] - intersection
        order = rest[(classes[rest] != classes[i]) | (intersection <= .5 * union)]


class PortableDetector:
    def __init__(self):
        self.session = None

    def predict(self, image, confidence=.35):
        if not .05 <= confidence <= .95:
            raise ValueError("Недопустимый порог")
        if self.session is None:
            import onnxruntime as ort
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 4
            self.session = ort.InferenceSession(str(BEST), opts, providers=["CPUExecutionProvider"])
        start = time.perf_counter()
        ratio = 640 / max(image.size)
        size = tuple(max(1, round(n * ratio)) for n in image.size)
        pad = tuple((640 - n) % 32 for n in size)
        left, top = (n // 2 for n in pad)
        canvas = Image.new("RGB", tuple(a+b for a,b in zip(size, pad)), (114,)*3)
        canvas.paste(image.resize(size, Image.Resampling.BILINEAR), (left, top))
        tensor = np.asarray(canvas, dtype=np.float32).transpose(2, 0, 1)[None] / 255
        raw = self.session.run(None, {"images": tensor})[0][0].T
        rows = raw[raw[:, 4:].max(axis=1) > confidence]
        scores = rows[:, 4:].max(axis=1)
        classes = rows[:, 4:].argmax(axis=1)
        center = rows[:, :2] - [left, top]
        half = rows[:, 2:4] / 2
        boxes = np.hstack((center-half, center+half)) / ratio
        boxes = np.clip(boxes, 0, image.size * 2)
        objects = []
        for i in suppress(boxes, scores, classes):
            idx = int(classes[i])
            name = NAMES[idx]
            objects.append(dict(class_id=idx, label_ru=RUSSIAN[name],
                                confidence=round(float(scores[i]), 6),
                                box_xyxy=boxes[i].round(2).tolist(), **{"class": name}))
            if len(objects) == 100:
                break
        elapsed = (time.perf_counter()-start)*1000
        return annotate(image, objects), objects, elapsed
