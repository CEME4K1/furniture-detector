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

def save_result(image, detections, path, *, source, confidence, elapsed_ms):
    path = Path(path)
    if path.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
        raise ValueError("Выберите расширение .png или .jpg для результата.")
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)
    write_json(path.with_suffix(".json"), {"source": Path(source).name, "image_size": list(image.size), "confidence_threshold": confidence, "elapsed_ms": round(elapsed_ms,2), "model": "control.onnx", "detections": detections, "note": "Confidence is a model score, not a calibrated probability of correctness."})
    return path
