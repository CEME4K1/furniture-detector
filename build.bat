@echo off
cd /d "%~dp0"
python -m PyInstaller --noconfirm --onefile --windowed --name FurnitureDetector --add-data "models/control.onnx;models" --exclude-module torch --exclude-module cv2 --exclude-module matplotlib --exclude-module scipy --exclude-module pandas --exclude-module onnx --exclude-module sympy --exclude-module IPython --exclude-module tkinter src/app.py
