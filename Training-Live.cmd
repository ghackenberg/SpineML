@echo off
cd /d "%~dp0"
title SpineML Progressive 1000
".venv\Scripts\python.exe" -u training_live.py
