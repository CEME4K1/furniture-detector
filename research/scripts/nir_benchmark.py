"""Measure the desktop detector pipeline on identical photos on CPU and CUDA."""
import argparse
import hashlib
import random
import statistics
import sys
from time import perf_counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from common import BEST, ROOT, write_json
from detector import Detector, load_image


def summary(values):
    ordered = sorted(values)
    position = .95 * (len(ordered) - 1)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    p95 = ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)
    return {key: round(value, 3) for key, value in {
        'median': statistics.median(values), 'p95': p95, 'min': min(values), 'max': max(values),
    }.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--repeats', type=int, default=5)
    args = parser.parse_args()
    import torch
    import ultralytics
    from PIL import Image

    if args.repeats < 1:
        parser.error('repeats must be positive')
    pictures = sorted(path for path in (ROOT / 'data/furniture/images/test').iterdir() if path.is_file())
    files = sorted(random.Random(20261203).sample(pictures, 8))
    report = {
        'weights': BEST.name, 'sha256': hashlib.sha256(BEST.read_bytes()).hexdigest(),
        'torch': torch.__version__, 'ultralytics': ultralytics.__version__,
        'seed': 20261203, 'repeats_per_image': args.repeats, 'confidence': .35,
        'scope': 'disk decode + detector.predict (prepare, infer, postprocess, annotate); no Qt or file export',
        'first_call_is': 'fresh detector after imports; one measurement per device; OS file cache not cleared',
        'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        'images': [], 'devices': {},
    }
    for path in files:
        with Image.open(path) as image:
            report['images'].append({'file': path.name, 'width': image.width, 'height': image.height})

    def measure(detector, path):
        started = perf_counter()
        image = load_image(path)
        decoded = perf_counter()
        _, detections, prediction_ms = detector.predict(image, .35)
        return {'file': path.name, 'decode_ms': round((decoded - started) * 1000, 3),
                'predict_ms': round(prediction_ms, 3), 'total_ms': round((perf_counter() - started) * 1000, 3),
                'objects': len(detections)}

    devices = [('CPU', 'cpu')]
    if torch.cuda.is_available():
        devices.append(('CUDA', '0'))
    for name, device in devices:
        detector = Detector(BEST, device)
        cold = measure(detector, files[0])
        for path in files:
            measure(detector, path)
        samples = [measure(detector, path) for _ in range(args.repeats) for path in files]
        report['devices'][name] = {
            'first_call': cold, 'samples': samples, 'sample_count': len(samples),
            'summary': {column: summary([row[column] for row in samples])
                        for column in ('decode_ms', 'predict_ms', 'total_ms')},
        }
        write_json(args.output, report)
        print(name, report['devices'][name]['summary'], flush=True)
        del detector


if __name__ == '__main__':
    main()
