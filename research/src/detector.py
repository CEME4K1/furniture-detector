"""Image inference shared by the desktop app and command-line utility."""
from pathlib import Path
import time
from PIL import Image, ImageOps, ImageDraw, ImageFont
from common import BEST, ROOT, NAMES, RUSSIAN, COLORS, write_json

def load_image(path):
    with Image.open(path) as source:
        if source.width * source.height > 40_000_000:
            raise ValueError("Изображение слишком большое. Уменьшите его до 40 мегапикселей.")
        return ImageOps.exif_transpose(source).convert("RGB")

def annotate(image, detections):
    image = image.copy()
    draw = ImageDraw.Draw(image)
    size = max(16, round(max(image.size) / 55))
    font_path = Path("C:/Windows/Fonts/segoeui.ttf")
    font = ImageFont.truetype(str(font_path), size) if font_path.exists() else ImageFont.load_default(size=size)
    for obj in detections:
        color = COLORS[obj["class_id"]]
        x1,y1,x2,y2 = obj["box_xyxy"]
        draw.rectangle((x1,y1,x2,y2), outline=color, width=max(2, size//7))
        text = f"{obj['label_ru']} {obj['confidence']:.0%}"
        box = draw.textbbox((0,0), text, font=font)
        width, height = box[2]-box[0]+12, box[3]-box[1]+10
        left = max(0, min(x1, image.width-width))
        top = max(0, y1-height)
        draw.rectangle((left,top,left+width,top+height), fill=color)
        draw.text((left+6,top+5-box[1]), text, font=font, fill=(12,18,28))
    return image

class Detector:
    def __init__(self, weights=BEST, device=None):
        self.weights = Path(weights)
        self.device = device
        self.model = None

    def load(self):
        if self.model is not None:
            return
        if not self.weights.is_file():
            raise FileNotFoundError("Обученная модель ещё не готова. Проверьте reports/training_status.json.")
        import torch
        from ultralytics import YOLO
        model = YOLO(str(self.weights))
        if list(model.names.values()) != NAMES:
            raise ValueError("Файл модели не соответствует пяти классам этого проекта.")
        self.device = self.device or ("0" if torch.cuda.is_available() else "cpu")
        self.model = model

    def predict(self, image, confidence=.35):
        if not 0.05 <= confidence <= .95:
            raise ValueError("Порог уверенности должен быть от 0.05 до 0.95.")
        self.load()
        started = time.perf_counter()
        result = self.model.predict(source=image, conf=confidence, iou=.5, imgsz=640,
                                    device=self.device, max_det=100, verbose=False)[0]
        boxes = result.boxes
        detections = []
        if boxes is not None:
            for coords, score, cls in zip(boxes.xyxy.cpu().tolist(), boxes.conf.cpu().tolist(), boxes.cls.cpu().tolist()):
                idx = int(cls)
                coords = [max(0,min(float(v),float(image.width if i%2==0 else image.height))) for i,v in enumerate(coords)]
                detections.append({"class_id": idx, "class": NAMES[idx], "label_ru": RUSSIAN[NAMES[idx]], "confidence": round(float(score),6), "box_xyxy": [round(v,2) for v in coords]})
        detections.sort(key=lambda row: row["confidence"], reverse=True)
        elapsed = (time.perf_counter()-started)*1000
        return annotate(image,detections), detections, elapsed

def save_result(image, detections, path, *, source, confidence, elapsed_ms):
    path = Path(path)
    if path.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
        raise ValueError("Выберите расширение .png или .jpg для результата.")
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)
    write_json(path.with_suffix(".json"), {"source": str(source), "image_size": list(image.size), "confidence_threshold": confidence, "elapsed_ms": round(elapsed_ms,2), "model": "furniture_best.pt", "detections": detections, "note": "Confidence is a model score, not a calibrated probability of correctness."})
    return path
