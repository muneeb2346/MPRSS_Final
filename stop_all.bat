@echo off
rem MPRSS - stop everything started by start_all.bat
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0stop_all.ps1"
echo.
pause
