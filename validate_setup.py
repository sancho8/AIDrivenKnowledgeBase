"""Quick validation script to test setup."""

import sys
import importlib.util


def check_module(name, package=None):
    """Check if a Python package is installed."""
    if package is None:
        package = name

    spec = importlib.util.find_spec(name)
    if spec is None:
        print(f"✗ {package} not installed")
        return False
    print(f"✓ {package} installed")
    return True


def main():
    """Run quick checks."""
    print("\n=== AI Knowledge Base Pipeline - Validation ===\n")

    # Check Python
    print("Python version:", sys.version)
    if sys.version_info < (3, 10):
        print("✗ Python 3.10+ required!")
        return False

    print("\n--- Python Packages ---")
    required_packages = [
        ("fastapi", "FastAPI"),
        ("uvicorn", "Uvicorn"),
        ("pydantic", "Pydantic"),
        ("qdrant_client", "Qdrant Client"),
        ("whisper", "OpenAI Whisper"),
        ("yt_dlp", "yt-dlp"),
        ("sentence_transformers", "Sentence Transformers"),
    ]

    all_installed = True
    for module_name, display_name in required_packages:
        if not check_module(module_name, display_name):
            all_installed = False

    if not all_installed:
        print("\n✗ Some packages are missing!")
        print("Run: pip install -r requirements.txt")
        return False

    print("\n--- External Requirements ---")

    # Check FFmpeg (optional but recommended)
    import subprocess
    try:
        subprocess.run(["ffmpeg", "-version"], capture_output=True, check=True)
        print("✓ FFmpeg installed")
    except (FileNotFoundError, subprocess.CalledProcessError):
        print("✗ FFmpeg not found (install for Whisper support)")
        print("  Windows: choco install ffmpeg")
        print("  macOS: brew install ffmpeg")
        print("  Linux: sudo apt-get install ffmpeg")

    print("\n✓ All essential packages installed!")
    print("\nNext steps:")
    print("1. Edit .env with your settings")
    print("2. Start Qdrant: docker-compose up -d qdrant")
    print("3. Run the API: python -m app.main")
    print("4. Visit: http://localhost:8000/docs")

    return True


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
