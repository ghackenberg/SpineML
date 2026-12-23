@echo off
cd /d "%~dp0"
title SpineML Monte Carlo Action Masking 1000
".venv\Scripts\python.exe" -u training_live.py --long-run
