# Мебель на фото

Программа для Windows x64 находит на фотографии кровати, диваны, стулья, столы и платяные шкафы. Модель YOLO11n работает локально на процессоре через ONNX Runtime. Фотографии остаются на компьютере.

## Запуск

Скачайте [FurnitureDetector.exe](https://github.com/CEME4K1/furniture-detector/releases/download/v1.0.0/FurnitureDetector.exe). Установка Python для EXE не нужна. При первом запуске дождитесь распаковки приложения. Сборка не подписана.

1. Откройте снимок в формате JPEG, PNG, BMP или WebP до 40 мегапикселей.
2. Нажмите «Распознать мебель». Начальный порог уверенности равен 35 %. При изменении порога запустите распознавание ещё раз.
3. Сохраните результат под новым именем. Рядом с изображением появится JSON с координатами в пикселях от левого верхнего угла.

Для проверки из PowerShell выполните в папке с программой и фотографией

    .\FurnitureDetector.exe --check photo.jpg result.png

## Результаты

На HomeObjects-3K отобрано 2 689 снимков. Для обучения использовано 2 016, для валидации 404, для теста 269. В [metrics.json](metrics.json) приведены метрики PyTorch и контрольные суммы весов.

| Версия | mAP50–95, валидация | mAP50–95, тест |
|---|---:|---:|
| Сентябрьская (app) | 0,5237 | 0,4622 |
| Контрольная (control) | 0,5263 | 0,4760 |
| Ещё пять эпох (candidate) | 0,5227 | 0,4616 |

Для экспорта выбрана контрольная модель по метрике валидации с ограничением на снижение AP отдельных классов. В автономной версии при пороге 35 % и IoU от 0,50 получено 624 верных обнаружения, 242 ложных срабатывания и 267 пропусков. [Разбивка по классам](portable_metrics.json). Из-за различий обработки изображений и рамок результаты двух реализаций могут отличаться. В тесте только 13 экземпляров кроватей. Уверенность модели не калибровалась.

## Сборка и тестирование

В командной строке Windows с Python 3.12 x64 выполните

    python -m venv .venv
    .venv\Scripts\activate.bat
    python -m pip install -r requirements.txt
    python -m unittest discover -s tests -v
    python src\app.py
    build.bat

Файл появится в dist. Встроенная модель находится в models/control.onnx.

## Эксперименты

В research сохранён отдельный проект PyTorch с исходной версией интерфейса. Для обучения использовались NVIDIA CUDA, PyTorch 2.7.1, torchvision 0.22.1 и Ultralytics 8.4.143. В отдельном окружении установите совместимые версии PyTorch и torchvision с CUDA, затем из каталога research выполните

    python -m pip install -r requirements.txt
    python scripts/download_assets.py
    python scripts/prepare_data.py
    python scripts/train.py
    python scripts/fine_tune.py
    python scripts/nir_compare.py control
    python scripts/nir_train_20261212.py

Загрузка [HomeObjects-3K](https://docs.ultralytics.com/datasets/detect/homeobjects-3k/) и исходных весов требует интернета. Внешние наборы Open Images и ADE20K в репозиторий не входят. Для ветки expanded необходима отдельная расширенная выборка. Веса control экспортированы через YOLO.export с format="onnx", dynamic=True, opset=17 и simplify=False.

## Лицензия

Код и модель на базе [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics) распространяются по [AGPL-3.0](LICENSE). Сторонние библиотеки сохраняют свои лицензии. Используются [Qt for Python](https://doc.qt.io/qtforpython-6/licenses.html), [ONNX Runtime](https://github.com/microsoft/onnxruntime), [NumPy](https://numpy.org/) и [Pillow](https://python-pillow.org/).
