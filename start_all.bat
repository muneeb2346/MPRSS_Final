@echo off
rem MPRSS - start everything.  Usage:  start_all.bat   (options: -DryRun  -NoEmulator  -NoPortal)
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0start_all.ps1" %*
echo.
pause
