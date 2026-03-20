# AI-Driven Knowledge Base Pipeline

A sophisticated system for transcribing YouTube videos, processing transcripts into chunks, storing them in a vector database (Qdrant), and providing RAG-ready access via API.

## Features

- 🎬 **YouTube Video Transcription**: Automatic download and transcription using OpenAI's Whisper
- 📄 **Intelligent Chunking**: Smart text segmentation with overlap for optimal RAG performance
- 🔍 **Vector Storage**: Semantic-ready storage in Qdrant with sentence-transformers embeddings
- 🚀 **RESTful API**: FastAPI endpoints for transcription initiation, status tracking, and semantic search
- 🔄 **Async Processing**: Background task processing for non-blocking transcription pipelines
- 📊 **Task Management**: Real-time job tracking with progress monitoring

## Architecture

```
AI Knowledge Base Pipeline
├── YouTube Transcription (Whisper)
├── Text Chunking (Semantic chunks with timestamps)
├── Embedding Generation (Sentence-Transformers)
└── Vector Storage (Qdrant DB)
    └── API Access (FastAPI)
```

## Prerequisites

- Python 3.10+
- FFmpeg (required by yt-dlp and Whisper)
  - **Windows**: `choco install ffmpeg` or download from https://ffmpeg.org
  - **macOS**: `brew install ffmpeg`
  - **Linux**: `sudo apt-get install ffmpeg`
- Qdrant (can run locally or use the provided Docker setup)

## Installation

1. **Clone the repository**:
```bash
cd c:\Projects\AIAcademy\AIDrivenKnowledgeBase
```

2. **Create a Python virtual environment**:
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS/Linux
python3 -m venv venv
source venv/bin/activate
```

3. **Install dependencies**:
```bash
pip install -r requirements.txt
```

4. **Set up environment variables**:
```bash
# Copy the example file
copy .env.example .env  # Windows
cp .env.example .env   # macOS/Linux

# Edit .env with your preferred settings
```

## Configuration

### Key Settings in `.env`

- **WHISPER_MODEL**: Model size (tiny, base, small, medium, large). Default: `base`
  - `tiny`: Fastest, least accurate (~75M parameters)
  - `base`: Good balance (~140M parameters)
  - `small`: Better accuracy (~244M parameters)
  - `medium`: High accuracy (~769M parameters)
  - `large`: Highest accuracy (~1550M parameters)

- **WHISPER_DEVICE**: `cpu` or `cuda` (GPU recommended for faster transcription)

- **QDRANT_DB_PATH**: Path for local persistent Qdrant storage

- **CHUNK_SIZE**: Character size of each text chunk (default: 512)

- **EMBEDDING_MODEL**: Sentence-transformers model (default: `all-MiniLM-L6-v2` - lightweight)

## Running Qdrant

### Option 1: Docker (Recommended)

```bash
docker run -p 6333:6333 \
  -v $(pwd)/data/qdrant:/qdrant/storage \
  qdrant/qdrant:latest
```

Or use Docker Compose:
```bash
docker-compose up -d qdrant
```

### Option 2: Embedded Qdrant (Development)

Set in `.env`:
```
QDRANT_USE_MEMORY=True  # For in-memory (testing)
# or
QDRANT_DB_PATH=./data/qdrant  # For local persistent storage
```

## Running the API

1. **Start the server**:
```bash
python -m app.main
```

The API will be available at `http://localhost:8000`

2. **Access API documentation**:
- Swagger UI: http://localhost:8000/docs
- ReDoc: http://localhost:8000/redoc

## API Endpoints

### Health Check
```bash
GET /api/v1/health
```

### Transcribe YouTube Video
```bash
POST /api/v1/transcribe
Content-Type: application/json

{
  "youtube_url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
  "language": "en"
}
```

**Response**:
```json
{
  "task_id": "550e8400-e29b-41d4-a716-446655440000",
  "status": "queued",
  "message": "Transcription task created. Use task_id to check progress."
}
```

### Check Transcription Status
```bash
GET /api/v1/transcribe/{task_id}
```

### Get Transcription Result
```bash
GET /api/v1/transcribe/{task_id}/result
```

### Search Knowledge Base
```bash
GET /api/v1/search?query=machine+learning&limit=5&score_threshold=0.5
```

**Response**:
```json
{
  "query": "machine learning",
  "result_count": 3,
  "results": [
    {
      "vector_id": "...",
      "score": 0.87,
      "content": "Machine learning is a subset of artificial intelligence...",
      "chunk_id": "chunk_0",
      "task_id": "550e8400-e29b-41d4-a716-446655440000",
      "start_time": null,
      "end_time": null
    }
  ]
}
```

### Get Collection Info
```bash
GET /api/v1/collection/info
```

### List Tasks
```bash
GET /api/v1/tasks?status=complete&limit=10
```

## Example Usage

### Python Client Example

```python
import requests
import time

API_BASE = "http://localhost:8000/api/v1"

# 1. Start transcription
response = requests.post(
    f"{API_BASE}/transcribe",
    json={
        "youtube_url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        "language": "en"
    }
)
task_id = response.json()["task_id"]
print(f"Started transcription: {task_id}")

# 2. Poll for completion
while True:
    status_response = requests.get(f"{API_BASE}/transcribe/{task_id}")
    status = status_response.json()
    
    if status["status"] == "complete":
        print("Transcription complete!")
        break
    
    print(f"Status: {status['status']}, Progress: {status['progress']}")
    time.sleep(5)

# 3. Get results
result_response = requests.get(f"{API_BASE}/transcribe/{task_id}/result")
result = result_response.json()
print(f"Video: {result['video_title']}")
print(f"Chunks: {result['chunk_count']}")

# 4. Search the knowledge base
search_response = requests.get(
    f"{API_BASE}/search",
    params={"query": "key topic from video", "limit": 5}
)
results = search_response.json()["results"]
for result in results:
    print(f"- {result['content'][:100]}... (Score: {result['score']:.2f})")
```

## Project Structure

```
AIDrivenKnowledgeBase/
├── app/
│   ├── api/
│   │   ├── routes.py              # API endpoints
│   │   └── __init__.py
│   ├── services/
│   │   ├── youtube_service.py     # YouTube transcription
│   │   ├── chunking_service.py    # Text chunking
│   │   ├── qdrant_service.py      # Vector DB integration
│   │   ├── task_manager.py        # Task orchestration
│   │   └── __init__.py
│   ├── models/
│   │   ├── schemas.py             # Pydantic models
│   │   └── __init__.py
│   ├── config/
│   │   ├── settings.py            # Configuration
│   │   └── __init__.py
│   ├── utils/
│   │   └── __init__.py
│   ├── main.py                    # FastAPI app
│   └── __init__.py
├── data/
│   ├── uploads/                   # Uploaded files
│   ├── transcripts/               # Saved transcripts
│   ├── temp/                      # Temporary files
│   └── qdrant/                    # Qdrant local DB
├── scripts/                       # Helper scripts
├── tests/                         # Unit tests
├── .env.example                   # Environment template
├── requirements.txt               # Python dependencies
├── docker-compose.yml             # Docker services
└── README.md                      # This file
```

## Performance Optimization

### Whisper Model Selection
- **Production with GPU**: Use `medium` or `large` model
- **Production with CPU**: Use `base` or `small` model
- **Development**: Use `tiny` for quick testing

### Chunk Size Tuning
- **RAG Quality**: 256-512 characters works best
- **Long Context**: Increase to 1024 for longer contexts
- **Overlap**: 10-15% of chunk_size is optimal

### Embedding Model
- **Lightweight (default)**: `all-MiniLM-L6-v2` - 22M parameters
- **Balanced**: `all-mpnet-base-v2` - 109M parameters
- **Best Quality**: `all-mpnet-large-v2` - 420M parameters

## Troubleshooting

### FFmpeg not found
```bash
# Windows
choco install ffmpeg

# macOS
brew install ffmpeg

# Linux
sudo apt-get install ffmpeg
```

### Qdrant connection error
- Ensure Qdrant is running on the configured host:port
- Check `QDRANT_HOST` and `QDRANT_PORT` in `.env`
- Verify network connectivity with `curl http://localhost:6333`

### Out of memory with large models
- Use smaller Whisper model (`base` instead of `large`)
- Use smaller embedding model
- Reduce batch sizes in `.env`
- Consider GPU acceleration

### Slow transcription
- **CPU**: Use smaller model or GPU
- **GPU**: Ensure CUDA is properly installed
- Set `WHISPER_DEVICE=cuda` in `.env`

## Next Steps

### Phase 2: AI Agent Notes Generation
- Implement AI agents for note generation
- Auto-tagging system with vector similarity
- Multi-chunk context understanding

### Phase 3: Knowledge Management
- Database for persistent storage
- Note versioning and history
- User management and permissions

### Phase 4: Frontend Client
- Web UI for transcription management
- Real-time search and exploration
- Knowledge base visualization

## Contributing

Contributions are welcome! Please ensure:
- Code follows PEP 8 style guide
- All tests pass
- New features have tests

## License

MIT License - see LICENSE file for details

## Support

For issues, questions, or suggestions:
- Check existing issues in the repository
- Create detailed bug reports with reproduction steps
- Include environment information (OS, Python version, etc.)

---

**Status**: 🚀 Alpha - Ready for development and testing
