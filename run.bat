@echo off
title VISION HUD - Real-Time Computer Vision Analytics Platform
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [INFO] Virtual environment not found. Running first-time setup ^(install.ps1^)...
    echo.
    powershell -ExecutionPolicy Bypass -File "%~dp0install.ps1"
    if %ERRORLEVEL% NEQ 0 (
        echo.
        echo [ERROR] Installation failed with code %ERRORLEVEL%.
        pause
        exit /b %ERRORLEVEL%
    )
)

".venv\Scripts\python.exe" main.py

if %ERRORLEVEL% NEQ 0 (
    echo.
    echo [ERROR] VISION HUD exited with error code %ERRORLEVEL%.
    echo To repair dependencies, run: powershell -ExecutionPolicy Bypass -File .\install.ps1
    pause
)
