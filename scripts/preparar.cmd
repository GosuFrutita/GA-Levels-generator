@echo off
rem Doble clic para preparar el proyecto en Windows (Rust, nivelga y Godot).
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0preparar.ps1" %*
pause
