@echo off
echo Starting Alzheimer's Classification Full Stack Application...
echo.

REM Get the current directory
set "PROJECT_DIR=%~dp0"

REM Start backend in a new window
echo Starting backend server...
start "Backend Server" cmd /k "cd /d "%PROJECT_DIR%" && start_backend.bat"

REM Wait a few seconds for backend to start
echo Waiting for backend to initialize...
timeout /t 5 /nobreak >nul

REM Start frontend in a new window
echo Starting frontend server...
start "Frontend Server" cmd /k "cd /d "%PROJECT_DIR%" && start_frontend.bat"

echo.
echo Both servers are starting in separate windows:
echo - Backend: http://127.0.0.1:8080
echo - Frontend: http://localhost:5173
echo.
echo You can close this window. The servers will continue running in their own windows.
echo To stop the servers, close their respective windows or press Ctrl+C in each.

pause
