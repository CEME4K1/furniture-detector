"""Exercise the real GUI, inference worker and exports on an unseen test photograph."""
import os
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
os.environ.setdefault("QT_QPA_PLATFORM","offscreen")
from common import write_json
from app import Window, configure_app
from detector import save_result
from PySide6.QtWidgets import QApplication
from PySide6.QtCore import QTimer
import json
import time

def main():
    app = QApplication([])
    configure_app(app)
    window = Window()
    window.resize(1260,840)
    window.show()
    manifest = json.loads((ROOT/"reports/dataset_manifest.json").read_text(encoding="utf-8"))
    # First test image with at least two annotated furniture objects; not chosen by prediction quality.
    candidate = next(row for row in manifest if row["split"]=="test" and row["objects"]>=2)
    source = ROOT/candidate["image"]
    assert window.load_path(source)
    assert window.run_button.isEnabled()
    window.predict()
    window.worker.failed.disconnect(window.prediction_failed)
    assert not window.open_button.isEnabled()
    started = time.monotonic()
    report = {"ok":False}
    def failed(message):
        report["error"] = message
        app.exit(1)
    window.worker.failed.connect(failed)
    def inspect():
        if time.monotonic()-started > 180:
            report["error"] = "GUI inference timeout"
            app.exit(1)
        elif window.worker is not None and not window.worker.isRunning():
            try:
                assert window.output_image is not None,"No prediction returned"
                assert window.table.rowCount()==len(window.detections)
                assert window.save_button.isEnabled()
                destination = ROOT/"results/examples/gui_sample.png"
                save_result(window.output_image,window.detections,destination,source=source,confidence=window.result_threshold,elapsed_ms=window.elapsed)
                window.grab().save(str(ROOT/"reports/app_preview.png"))
                # Changing the threshold must not silently alter the metadata of the existing result.
                previous = window.result_threshold
                window.slider.setValue(50)
                assert window.result_threshold==previous
                report.update({"ok":True,"source":str(source.relative_to(ROOT)),"detections":len(window.detections),"elapsed_ms":window.elapsed,"device":window.detector.device,"screenshot":"reports/app_preview.png","checks":["image loading","worker inference","controls disabled while busy","table populated","image and JSON export","threshold/result consistency"]})
                app.exit(0)
            except Exception as exc:
                report["error"] = str(exc)
                app.exit(1)
    timer = QTimer()
    timer.timeout.connect(inspect)
    timer.start(100)
    code = app.exec()
    write_json(ROOT/"reports/app_verification.json",report)
    print(json.dumps(report,ensure_ascii=False,indent=2))
    return code

if __name__=="__main__":
    sys.exit(main())
