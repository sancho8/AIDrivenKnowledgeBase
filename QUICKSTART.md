# Quick Start Guide

Get up and running with the AI Knowledge Base Pipeline in 5 minutes!

## Prerequisites

- **Python 3.10+**
- **FFmpeg** (for audio processing)
  - Windows: `choco install ffmpeg`
  - macOS: `brew install ffmpeg`  
  - Linux: `sudo apt-get install ffmpeg`

## 1. Setup (Choose Your Platform)

### Windows
```bash
setup.bat
```

### macOS/Linux
```bash
chmod +x setup.sh
./setup.sh
```

### Manual Setup
```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # macOS/Linux
venv\Scripts\activate     # Windows

# Install dependencies
pip install -r requirements.txt

# Create config
copy .env.example .env  # Windows
cp .env.example .env   # macOS/Linux

# Create data directories
mkdir -p data/{uploads,transcripts,temp,qdrant}
```

## 2. Start Qdrant Vector Database

### Option A: Docker (Recommended)
```bash
docker-compose up -d qdrant
```

### Option B: Embedded Mode
Edit `.env`:
```
QDRANT_USE_MEMORY=True
```
(Note: Data will be lost when service stops)

### Option C: Persistent Local Storage
Edit `.env`:
```
QDRANT_DB_PATH=./data/qdrant
```

## 3. Configure Settings

Edit `.env` to customize:
```
# Whisper model (tiny, base, small, medium, large)
WHISPER_MODEL=base

# Use GPU if available for faster transcription
WHISPER_DEVICE=cpu  # or 'cuda'

# Text chunking
CHUNK_SIZE=512
CHUNK_OVERLAP=50

# Embedding model (for semantic search)
EMBEDDING_MODEL=all-MiniLM-L6-v2
```

## 4. Run the API

```bash
python -m app.main
```

Expected output:
```
INFO:     Uvicorn running on http://0.0.0.0:8000
INFO:     Application startup complete
```

## 5. Use the API

### Via Web Interface
Open browser: http://localhost:8000/docs

### Via curl

**Transcribe a YouTube video**:
```bash
curl -X POST "http://localhost:8000/api/v1/transcribe" \
  -H "Content-Type: application/json" \
  -d '{
    "youtube_url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
    "language": "en"
  }'
```

Response:
```json
{
  "task_id": "550e8400-e29b-41d4-a716-446655440000",
  "status": "queued",
  "message": "Transcription task created..."
}
```

**Check status**:
```bash
curl "http://localhost:8000/api/v1/transcribe/{task_id}"
```

**Search knowledge base**:
```bash
curl "http://localhost:8000/api/v1/search?query=machine+learning&limit=5"
```

### Via Python

```python
import requests
import time

# Start transcription
response = requests.post(
    "http://localhost:8000/api/v1/transcribe",
    json={
        "youtube_url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        "language": "en"
    }
)
task_id = response.json()["task_id"]

# Wait for completion
while True:
    status = requests.get(f"http://localhost:8000/api/v1/transcribe/{task_id}").json()
    if status["status"] == "complete":
        break
    print(f"Status: {status['progress']['stage']}")
    time.sleep(5)

# Get results
result = requests.get(f"http://localhost:8000/api/v1/transcribe/{task_id}/result").json()
print(f"Video: {result['video_title']}")
print(f"Chunks created: {result['chunk_count']}")

# Search
search = requests.get(
    "http://localhost:8000/api/v1/search",
    params={"query": "your search query"}
).json()
for result in search["results"]:
    print(f"- {result['content'][:100]}... (Score: {result['score']:.2f})")
```

## Troubleshooting

### "QDRANT ConnectionError"
- Make sure Qdrant is running: `docker-compose ps`
- Or configure embedded mode in `.env`
- Check `QDRANT_HOST` and `QDRANT_PORT` settings

### "FFmpeg not found"
- Install: `choco install ffmpeg` (Windows)
- Or `brew install ffmpeg` (macOS)

### "Out of memory with Whisper"
- Use smaller model: Change `WHISPER_MODEL=tiny` in `.env`
- Or enable GPU: Change `WHISPER_DEVICE=cuda` (requires CUDA)

### "API not responding"
- Check if server is running: `http://localhost:8000/api/v1/health`
- Check logs for errors
- Ensure firewall allows port 8000

## API Documentation

Full API docs available at: **http://localhost:8000/docs**

Interactive API testing with Swagger UI!

## Next Steps

1. **Explore the API**: Visit http://localhost:8000/docs
2. **Process Videos**: Start transcribing YouTube videos
3. **Search Knowledge**: Query the vector database
4. **Monitor Tasks**: Track transcription progress
5. **Customize**: Adjust settings for your use case

## Development

### Run validation
```bash
python validate_setup.py
```

### Check logs
```bash
# On Windows
type nul >> app.log

# On macOS/Linux
tail -f app.log
```

### Project structure
```
app/
├── api/              # FastAPI routes
├── services/         # Core services
├── models/           # Pydantic schemas
└── config/           # Configuration

data/
├── uploads/          # Uploaded files
├── transcripts/      # Saved transcripts
├── temp/             # Temporary files
└── qdrant/           # Vector database
```

## Performance Tips

- **First run**: The embedding model will download (~1.3GB total for all models)
- **Transcription speed**: Depends on video length and Whisper model size
- **GPU acceleration**: 5-10x faster with CUDA-capable GPU
- **Batch processing**: Multiple tasks can run concurrently

## Production Deployment

For production use, consider:
- Using external Qdrant instance
- Database for persistent task storage
- Load balancing for multiple API instances
- Docker containerization
- Environment-specific configurations

See `Dockerfile` and `docker-compose.yml` for containerization examples.

---

**Questions?** See [README.md](README.md) for detailed documentation.
