@echo off
echo ========================================
echo CLEANUP AND RESTART
echo ========================================
echo.

echo [1/4] Stopping servers...
taskkill /F /IM python.exe 2>nul
taskkill /F /IM node.exe 2>nul
timeout /t 2 /nobreak >nul
echo Servers stopped.
echo.

echo [2/4] Deleting ALL databases (v3 and others)...
cd web_app\backend
del *.db 2>nul
echo Databases deleted.
cd ..\..
echo.

echo [3/4] Ensuring critical libraries...
pip install bcrypt==3.2.0

echo [4/4] Starting servers...
start "Backend Server" cmd /k "cd web_app\backend && python run_server.py"
start "Frontend Server" cmd /k "cd web_app\frontend && npm run dev"

echo.
echo ========================================
echo SYSTEM CLEAN AND RESTARTED
echo ========================================
echo.
echo 1. Go to http://localhost:5173
echo 2. CREATE A NEW ACCOUNT
echo 3. Try to analyze an image
echo.
pause
