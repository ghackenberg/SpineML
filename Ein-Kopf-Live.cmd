@echo off
cd /d "%~dp0"
title SpineML Monte Carlo Log-Wartekosten 200
".venv\Scripts\python.exe" -u training_live.py --logwait
