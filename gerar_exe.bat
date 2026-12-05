@echo off
title Gerador de .EXE - NeuroRunner
echo [1/3] Limpando builds anteriores e instalando dependencias...
rmdir /s /q build dist 2>nul
del /q NeuroRunner.spec 2>nul
python -m pip install -q -r requirements.txt pyinstaller
echo.
echo [2/3] Empacotando tudo em 1 unico arquivo .exe...
python -m PyInstaller --noconfirm --onefile --windowed --name "NeuroRunner" --add-data "assets;assets" --hidden-import "brain_viewer" --hidden-import "editor_game" main.py
echo.
echo [3/3] Pronto! O seu executavel unico esta em:
echo %cd%\dist\NeuroRunner.exe
echo.
pause
