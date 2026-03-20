#!/bin/bash

# Quick setup script for AI Knowledge Base Pipeline on macOS/Linux

echo ""
echo "========================================"
echo "AI Knowledge Base Pipeline - Setup"
echo "========================================"
echo ""

# Check Python version
if ! command -v python3 &> /dev/null; then
    echo "ERROR: Python 3 is not installed"
    echo "Please install Python 3.10+ from https://www.python.org"
    exit 1
fi

echo "[1/5] Checking Python version..."
python3 --version

# Check FFmpeg
echo ""
echo "[2/5] Checking FFmpeg installation..."
if ! command -v ffmpeg &> /dev/null; then
    echo "WARNING: FFmpeg is not installed"
    echo "Install it with:"
    echo "  macOS: brew install ffmpeg"
    echo "  Linux: sudo apt-get install ffmpeg"
    echo ""
    read -p "Press Enter to continue without FFmpeg (not recommended)..."
fi

# Create virtual environment
echo ""
echo "[3/5] Creating Python virtual environment..."
if [ -d "venv" ]; then
    echo "Virtual environment already exists"
else
    python3 -m venv venv
    echo "Virtual environment created"
fi

# Activate virtual environment
echo ""
echo "[4/5] Activating virtual environment..."
source venv/bin/activate

# Install dependencies
echo ""
echo "[5/5] Installing dependencies..."
pip install --upgrade pip
pip install -r requirements.txt

# Create .env file
echo ""
echo "Setting up configuration..."
if [ -f ".env" ]; then
    echo ".env file already exists"
else
    cp .env.example .env
    echo ".env file created from template"
    echo "Please edit .env with your preferred settings"
fi

# Create data directories
echo ""
echo "Creating data directories..."
mkdir -p data/{uploads,transcripts,temp,qdrant}

echo ""
echo "========================================"
echo "Setup completed successfully!"
echo "========================================"
echo ""
echo "Next steps:"
echo "1. Edit .env file with your preferred settings"
echo "2. Start Qdrant:"
echo "   - Option A: Run with Docker: docker-compose up -d qdrant"
echo "   - Option B: Use embedded/memory mode in .env"
echo "3. Run the API: python -m app.main"
echo "4. Visit: http://localhost:8000/docs"
echo ""
