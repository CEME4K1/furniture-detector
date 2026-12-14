import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from common import ROOT
from detector import Detector, load_image, save_result
import argparse
from datetime import datetime

def main():
    parser = argparse.ArgumentParser(description="Find five furniture categories in a photograph")
    parser.add_argument("image",type=Path)
    parser.add_argument("--confidence",type=float,default=.35)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--device",default=None)
    args = parser.parse_args()
    output = args.output or ROOT/"results/predictions"/f"{args.image.stem}_{datetime.now():%Y%m%d_%H%M%S_%f}.png"
    if output.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
        parser.error("Output must have a .png or .jpg extension")
    if output.resolve() == args.image.resolve():
        parser.error("Output must not overwrite the input")
    if output.exists() or output.with_suffix(".json").exists():
        parser.error("Output already exists; choose another name")
    image,objects,elapsed = Detector(device=args.device).predict(load_image(args.image),args.confidence)
    saved = save_result(image,objects,output,source=args.image,confidence=args.confidence,elapsed_ms=elapsed)
    print(f"Objects: {len(objects)}; processing: {elapsed:.0f} ms; saved: {saved}")

if __name__ == "__main__":
    main()
