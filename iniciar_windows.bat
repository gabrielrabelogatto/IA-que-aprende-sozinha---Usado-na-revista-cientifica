@echo off
title NeuroRunner - IA Evolutiva
echo Verificando dependencias...
python -m pip install -q -r requirements.txt
echo Iniciando NeuroRunner...
python main.py
pause
