@echo off
cd /d "%~dp0"
title SpineML Monte Carlo Action Masking 200
".venv\Scripts\python.exe" -u training_live.py --masked
