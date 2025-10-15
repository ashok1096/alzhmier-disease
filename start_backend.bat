@echo off
echo Starting Alzheimer's Classification Backend...
echo.

REM Navigate to the project root directory
cd /d "%~dp0"

REM Check if virtual environment exists
if not exist "venv\" (
    echo Creating virtual environment...
    python -m venv venv
)

REM Activate virtual environment
echo Activating virtual environment...
call venv\Scripts\activate.bat

REM Install requirements if they exist
if exist "requirements.txt" (
    echo Installing requirements...
    pip install -r requirements.txt
)

REM Install additional dependencies for the webapp
echo Installing webapp dependencies...
pip install fastapi uvicorn python-multipart pillow opencv-python tensorflow pydicom

REM Start the backend server
echo.
echo Starting FastAPI backend server on http://127.0.0.1:8080
echo Press Ctrl+C to stop the server
echo.
python simple_backend.py

pause
