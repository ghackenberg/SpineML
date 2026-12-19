@echo off
cd /d "%~dp0"
title SpineML Training - Live
".venv\Scripts\python.exe" -u training_live.py
