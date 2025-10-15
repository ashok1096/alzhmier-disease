@echo off
echo Starting Alzheimer's Classification Frontend...
echo.

REM Navigate to the frontend directory
cd /d "%~dp0\webapp\frontend"

REM Check if node_modules exists
if not exist "node_modules\" (
    echo Installing npm dependencies...
    npm install
)

REM Set environment variable for backend URL
set VITE_BACKEND_URL=http://127.0.0.1:8080

REM Start the development server
echo.
echo Starting Vite development server...
echo Frontend will be available at http://localhost:5173
echo Backend API URL: %VITE_BACKEND_URL%
echo Press Ctrl+C to stop the server
echo.
npm run dev

pause
