@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo.
    echo  VoiceForge environment not found.
    echo  Create it with: python -m venv .venv
    echo  Then install:   .venv\Scripts\python.exe -m pip install -r requirements.txt
    echo.
    pause
    exit /b 1
)

echo Starting VoiceForge...
echo The browser should open automatically.
echo Press Ctrl+C in this window to stop the server.
echo.

".venv\Scripts\python.exe" app.py --open %*

if errorlevel 1 (
    echo.
    echo VoiceForge stopped with an error.
    pause
)