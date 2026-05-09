@echo off
title DisasterIQ Demo Launcher
echo ============================================================
echo   DisasterIQ — Final Year Project Local Deployment
echo ============================================================
echo.
echo [1/2] Starting Flask Backend...
start cmd /k "cd backend && python app.py"

echo [2/2] Launching Web Interface...
timeout /t 5 >nul
start http://127.0.0.1:5000/form.html

echo.
echo ============================================================
echo   SYSTEM READY: Check your browser for the Report Form.
echo   NOTE: Keep the backend window open during the demo.
echo ============================================================
pause
