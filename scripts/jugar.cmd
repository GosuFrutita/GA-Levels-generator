@echo off
rem Doble clic para jugar en Windows. Prepara lo que falte la primera vez.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0jugar.ps1" %*
if errorlevel 1 pause
