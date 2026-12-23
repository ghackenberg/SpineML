@echo off
cd /d "%~dp0"
title SpineML Monte Carlo 200
".venv\Scripts\python.exe" -u training_live.py --two-head
