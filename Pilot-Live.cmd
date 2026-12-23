@echo off
cd /d "%~dp0"
title SpineML Monte Carlo Action Masking Pilot 100
".venv\Scripts\python.exe" -u training_live.py --pilot
