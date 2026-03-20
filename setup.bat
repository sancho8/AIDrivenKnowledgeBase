@echo off
REM Quick setup script for AI Knowledge Base Pipeline on Windows

echo.
echo ========================================
echo AI Knowledge Base Pipeline - Setup
echo ========================================
echo.

REM Check Python version
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo ERROR: Python is not installed or not in PATH
    echo Please install Python 3.10+ from https://www.python.org
    pause
    exit /b 1
)

echo [1/5] Checking Python version...
python --version

REM Check FFmpeg
echo.
echo [2/5] Checking FFmpeg installation...
ffmpeg -version >nul 2>&1
if %errorlevel% neq 0 (
    echo WARNING: FFmpeg is not installed or not in PATH
    echo You can install it with: choco install ffmpeg
    echo Or download from: https://ffmpeg.org/download.html
    echo.
    pause
)

REM Create virtual environment
echo.
echo [3/5] Creating Python virtual environment...
if exist venv (
    echo Virtual environment already exists
) else (
    python -m venv venv
    echo Virtual environment created
)

REM Activate virtual environment
echo.
echo [4/5] Activating virtual environment...
call venv\Scripts\activate.bat

REM Install dependencies
echo.
echo [5/5] Installing dependencies...
pip install --upgrade pip
pip install -r requirements.txt

REM Create .env file
echo.
echo Setting up configuration...
if exist .env (
    echo .env file already exists
) else (
    copy .env.example .env
    echo .env file created from template
    echo Please edit .env with your preferred settings
)

REM Create data directories
echo.
echo Creating data directories...
if not exist data mkdir data
if not exist data\uploads mkdir data\uploads
if not exist data\transcripts mkdir data\transcripts
if not exist data\temp mkdir data\temp
if not exist data\qdrant mkdir data\qdrant

echo.
echo ========================================
echo Setup completed successfully!
echo ========================================
echo.
echo Next steps:
echo 1. Edit .env file with your preferred settings
echo 2. Start Qdrant:
echo    - Option A: Run with Docker: docker-compose up -d qdrant
echo    - Option B: Use embedded/memory mode in .env
echo 3. Run the API: python -m app.main
echo 4. Visit: http://localhost:8000/docs
echo.
pause
