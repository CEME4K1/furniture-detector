"""Russian desktop interface. Neural inference runs off the GUI thread."""
import sys
from datetime import datetime
from pathlib import Path
from common import ROOT, BEST
from portable import PortableDetector as Detector
from detector import load_image, save_result
from PIL.ImageQt import ImageQt
from PySide6.QtCore import Qt, QThread, Signal, QTimer
from PySide6.QtGui import QPixmap, QCloseEvent, QFontDatabase, QFont
from PySide6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QFileDialog, QSlider, QTableWidget, QTableWidgetItem,
    QHeaderView, QMessageBox, QFrame, QSplitter, QAbstractItemView)

STYLE = """
QWidget { background: #0e1522; color: #e8edf5; font-family: 'Segoe UI'; font-size: 14px; }
QLabel#title { font-size: 29px; font-weight: 700; }
QLabel#subtitle, QLabel#muted { color: #94a3b8; }
QLabel#badge { color: #78dfbd; background: #143329; padding: 7px 12px; border-radius: 8px; }
QFrame#panel { background: #172132; border: 1px solid #28364b; border-radius: 12px; }
QFrame#panel QLabel { background: transparent; }
QPushButton { background: #26354b; border: 1px solid #36465e; border-radius: 8px; padding: 11px 16px; font-weight: 600; }
QPushButton:hover { background: #344761; }
QPushButton:disabled { color: #607087; background: #1c2738; border-color: #263347; }
QPushButton#primary { background: #4f78ed; border: none; color: white; }
QPushButton#primary:hover { background: #6289fb; }
QPushButton#primary:disabled { background: #293b63; color: #8292b0; }
QSlider::groove:horizontal { height: 5px; background: #33445f; border-radius: 2px; }
QSlider::handle:horizontal { width: 17px; margin: -6px 0; background: #8baaff; border-radius: 8px; }
QTableWidget { border: 1px solid #28364b; border-radius: 8px; background: #121d2d; gridline-color: #28364b; }
QHeaderView::section { background: #1e2d43; color: #c3cddd; border: none; padding: 8px; }
QTableWidget::item { padding: 5px; }
QSplitter::handle { background: #0e1522; width: 10px; }
QStatusBar { color: #a2b0c4; }
"""

def configure_app(app):
    # Explicit registration also makes Cyrillic available in Qt's offscreen renderer.
    for name in ("segoeui.ttf", "segoeuib.ttf"):
        font = Path("C:/Windows/Fonts") / name
        if font.exists():
            QFontDatabase.addApplicationFont(str(font))
    app.setFont(QFont("Segoe UI",10))
    app.setStyle("Fusion")
    app.setStyleSheet(STYLE)

class Preview(QLabel):
    def __init__(self, placeholder):
        super().__init__(placeholder)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(220,220)
        self.setWordWrap(True)
        self.setStyleSheet("background:#101a29; color:#71829c; border-radius:8px; padding:8px;")
        self.original = None
    def set_image(self, image):
        self.original = QPixmap.fromImage(ImageQt(image).copy())
        self.refresh()
    def clear_image(self, text):
        self.original = None
        self.clear()
        self.setText(text)
    def refresh(self):
        if self.original is not None:
            self.setPixmap(self.original.scaled(max(1,self.width()-16),max(1,self.height()-16),Qt.AspectRatioMode.KeepAspectRatio,Qt.TransformationMode.SmoothTransformation))
    def resizeEvent(self,event):
        super().resizeEvent(event)
        self.refresh()

class PredictionWorker(QThread):
    completed = Signal(object,object,float)
    failed = Signal(str)
    def __init__(self, detector, image, threshold):
        super().__init__()
        self.detector,self.image,self.threshold = detector,image,threshold
    def run(self):
        try:
            self.completed.emit(*self.detector.predict(self.image,self.threshold))
        except Exception as exc:
            self.failed.emit(str(exc))

class Window(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Мебель на фото · НИР")
        self.resize(1260,820)
        self.setMinimumSize(980,680)
        self.detector = Detector()
        self.worker = None
        self.input_image = self.output_image = self.source = None
        self.detections = []
        self.elapsed = 0.
        self.result_threshold = .35
        self.pending_threshold = .35
        root = QWidget()
        self.setCentralWidget(root)
        layout = QVBoxLayout(root)
        layout.setContentsMargins(28,24,28,18)
        layout.setSpacing(16)
        header = QHBoxLayout()
        titles = QVBoxLayout()
        title = QLabel("Мебель на фото")
        title.setObjectName("title")
        subtitle = QLabel("Обнаружение предметов интерьера  /  Исследовательский проект")
        subtitle.setObjectName("subtitle")
        titles.addWidget(title)
        titles.addWidget(subtitle)
        header.addLayout(titles,1)
        self.badge = QLabel("ЛОКАЛЬНО · 5 КЛАССОВ")
        self.badge.setObjectName("badge")
        header.addWidget(self.badge)
        layout.addLayout(header)
        controls = QHBoxLayout()
        self.open_button = QPushButton("Выбрать фотографию")
        self.open_button.clicked.connect(self.open_file)
        self.run_button = QPushButton("Распознать мебель")
        self.run_button.setObjectName("primary")
        self.run_button.setEnabled(False)
        self.run_button.clicked.connect(self.predict)
        self.save_button = QPushButton("Сохранить результат")
        self.save_button.setEnabled(False)
        self.save_button.clicked.connect(self.save)
        controls.addWidget(self.open_button)
        controls.addWidget(self.run_button)
        controls.addWidget(self.save_button)
        controls.addStretch()
        self.threshold_label = QLabel("Порог: 35%")
        controls.addWidget(self.threshold_label)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(5,95)
        self.slider.setValue(35)
        self.slider.setFixedWidth(150)
        self.slider.valueChanged.connect(self.threshold_changed)
        controls.addWidget(self.slider)
        layout.addLayout(controls)
        self.filename = QLabel("Выберите JPG, PNG или WebP. Изображение обрабатывается на этом компьютере.")
        self.filename.setObjectName("muted")
        layout.addWidget(self.filename)
        self.before = Preview("Исходная фотография\n\nЗагрузите снимок комнаты или отдельного предмета")
        self.after = Preview("Результат распознавания\n\nЗдесь появятся рамки и названия мебели")
        splitter = QSplitter(Qt.Orientation.Horizontal)
        for title, preview in (("01  Исходное изображение",self.before),("02  Найденная мебель",self.after)):
            panel = QFrame()
            panel.setObjectName("panel")
            p = QVBoxLayout(panel)
            p.setContentsMargins(14,12,14,14)
            p.addWidget(QLabel(title))
            p.addWidget(preview,1)
            splitter.addWidget(panel)
        splitter.setSizes([600,600])
        layout.addWidget(splitter,1)
        self.summary = QLabel("Классы: кровать · диван · стул · стол · платяной шкаф")
        layout.addWidget(self.summary)
        self.table = QTableWidget(0,3)
        self.table.setHorizontalHeaderLabels(["Предмет","Уверенность модели","Рамка, пиксели (x₁, y₁, x₂, y₂)"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.verticalHeader().hide()
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setMaximumHeight(165)
        layout.addWidget(self.table)
        note = QLabel("Уверенность — оценка модели, а не гарантия. Мелкие и перекрытые предметы могут быть пропущены.")
        note.setObjectName("muted")
        layout.addWidget(note)
        self.statusBar().showMessage("Модель готова" if BEST.exists() else "Не найден файл control.onnx.")

    def open_file(self):
        path,_ = QFileDialog.getOpenFileName(self,"Выберите фотографию",str(Path.home() / "Pictures"),"Изображения (*.jpg *.jpeg *.png *.webp *.bmp)")
        if path:
            self.load_path(path)

    def load_path(self,path):
        try:
            image = load_image(path)
        except Exception as exc:
            QMessageBox.warning(self,"Не удалось открыть изображение",str(exc))
            return False
        self.input_image,self.source = image,Path(path)
        self.output_image = None
        self.detections = []
        self.before.set_image(image)
        self.after.clear_image("Нажмите «Распознать мебель»")
        self.table.setRowCount(0)
        self.save_button.setEnabled(False)
        self.run_button.setEnabled(True)
        self.filename.setText(f"{Path(path).name}  ·  {image.width} × {image.height} пикселей")
        self.summary.setText("Фотография загружена. Готово к распознаванию.")
        return True

    def threshold_changed(self,value):
        self.threshold_label.setText(f"Порог: {value}%")
        if self.output_image is not None and value/100 != self.result_threshold:
            self.statusBar().showMessage("Порог изменён. Нажмите «Распознать мебель», чтобы обновить результат.")

    def busy(self,value):
        self.open_button.setEnabled(not value)
        self.run_button.setEnabled(not value and self.input_image is not None)
        self.slider.setEnabled(not value)
        self.save_button.setEnabled(not value and self.output_image is not None)

    def predict(self):
        if self.input_image is None or (self.worker is not None and self.worker.isRunning()):
            return
        self.busy(True)
        self.pending_threshold = self.slider.value()/100
        self.statusBar().showMessage("Распознавание… При первом запуске загрузка модели занимает несколько секунд.")
        self.worker = PredictionWorker(self.detector,self.input_image,self.pending_threshold)
        self.worker.completed.connect(self.predicted)
        self.worker.failed.connect(self.prediction_failed)
        self.worker.finished.connect(self.prediction_finished)
        self.worker.start()

    def prediction_finished(self):
        self.busy(False)

    def predicted(self,image,detections,elapsed):
        self.result_threshold = self.pending_threshold
        self.output_image,self.detections,self.elapsed = image,detections,elapsed
        self.after.set_image(image)
        self.table.setRowCount(len(detections))
        for row,obj in enumerate(detections):
            for col,text in enumerate((obj["label_ru"],f"{obj['confidence']:.1%}",", ".join(str(round(v)) for v in obj["box_xyxy"]))):
                self.table.setItem(row,col,QTableWidgetItem(text))
        message = f"Найдено объектов: {len(detections)}  ·  Обработка: {elapsed/1000:.2f} с  ·  Порог: {self.result_threshold:.0%}"
        if not detections:
            message = "Мебель не найдена при выбранном пороге. Попробуйте другой снимок или снизьте порог."
        self.summary.setText(message)
        self.statusBar().showMessage("Готово. Можно сохранить изображение и JSON с координатами.")

    def prediction_failed(self,message):
        self.statusBar().showMessage("Распознавание не выполнено")
        QMessageBox.warning(self,"Ошибка распознавания",message)

    def save(self):
        if self.output_image is None:
            return
        default = self.source.parent / f"{self.source.stem}_{datetime.now():%Y%m%d_%H%M%S_%f}.png"
        path,_ = QFileDialog.getSaveFileName(self,"Сохранить результат",str(default),"PNG (*.png);;JPEG (*.jpg)")
        if not path:
            return
        if not Path(path).suffix:
            path += ".png"
            if Path(path).exists() and QMessageBox.question(self,"Заменить изображение?","Изображение с таким именем уже существует. Заменить его?") != QMessageBox.StandardButton.Yes:
                return
        if Path(path).suffix.lower() not in {".png", ".jpg", ".jpeg"}:
            QMessageBox.warning(self,"Неподдерживаемый формат","Сохраните изображение с расширением .png или .jpg.")
            return
        if Path(path).resolve() == self.source.resolve():
            QMessageBox.warning(self,"Выберите другое имя","Сохраните результат отдельно от исходной фотографии.")
            return
        if Path(path).with_suffix(".json").exists():
            if QMessageBox.question(self,"Заменить данные?","JSON с таким именем уже существует. Заменить его?") != QMessageBox.StandardButton.Yes:
                return
        try:
            saved = save_result(self.output_image,self.detections,path,source=self.source,confidence=self.result_threshold,elapsed_ms=self.elapsed)
            self.statusBar().showMessage(f"Сохранены изображение и JSON: {saved}")
        except Exception as exc:
            QMessageBox.warning(self,"Ошибка сохранения",str(exc))

    def closeEvent(self,event: QCloseEvent):
        if self.worker is not None and self.worker.isRunning():
            self.statusBar().showMessage("Дождитесь завершения распознавания перед закрытием окна.")
            event.ignore()
        else:
            event.accept()

def main():
    app = QApplication(sys.argv)
    configure_app(app)
    window = Window()
    if len(sys.argv) == 4 and sys.argv[1] == "--check":
        image = load_image(sys.argv[2])
        result, objects, elapsed = window.detector.predict(image)
        save_result(result, objects, sys.argv[3], source=sys.argv[2], confidence=.35, elapsed_ms=elapsed)
        return
    window.show()
    sys.exit(app.exec())

if __name__ == "__main__":
    main()
