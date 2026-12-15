@echo off
REM 🚀 Air Traffic Intelligence - ONE-CLICK STARTUP (Windows)

cls
echo.
echo ╔═══════════════════════════════════════════════════════════════╗
echo ║                                                               ║
echo ║     🚀 Air Traffic Intelligence - Startup Bot 🚀             ║
echo ║                                                               ║
echo ║            Starting API + UI + Dashboard...                  ║
echo ║                                                               ║
echo ╚═══════════════════════════════════════════════════════════════╝
echo.

REM بررسی Python
python --version >nul 2>&1
if errorlevel 1 (
    echo ❌ Python not found. Please install Python 3.8+
    pause
    exit /b 1
)

echo ✓ Python found: 
python --version
echo.

REM اجرای startup.py
python startup.py

pause
