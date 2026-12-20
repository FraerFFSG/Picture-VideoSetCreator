@echo off
cd /d "%~dp0"
"%~dp0Runtime\python\python.exe" "%~dp0App\main.py" %*
pause
