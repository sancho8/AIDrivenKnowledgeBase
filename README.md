# AI-Driven Knowledge Base Pipeline

A sophisticated system for transcribing YouTube videos, processing transcripts into chunks, storing them in a vector database (Qdrant), and providing RAG-ready access via API.

## Features

- 🎬 **YouTube Video Transcription**: Automatic download and transcription using OpenAI's Whisper
- 📄 **Intelligent Chunking**: Smart text segmentation with overlap for optimal RAG performance
- 🔍 **Vector Storage**: Semantic-ready storage in Qdrant with sentence-transformers embeddings
- 🚀 **RESTful API**: FastAPI endpoints for transcription initiation, status tracking, and semantic search
- 🔄 **Async Processing**: Background task processing for non-blocking transcription pipelines
- 📊 **Task Management**: Real-time job tracking with persistent storage (survives restarts)
- 🤖 **Notes Agents**: LangChain multi-agent pipeline that auto-generates structured notes (summary, key ideas, checklist, tags) after each transcription
- 🏷️ **LLM Tagging**: Tags are inferred by a local Ollama model (`llama3.2:3b`) for open-vocabulary coverage, with a heuristic fallback when Ollama is unavailable

## Architecture

```
AI Knowledge Base Pipeline
├── YouTube Transcription (Whisper)
├── Text Chunking (Semantic chunks with timestamps)
├── Embedding Generation (Sentence-Transformers)
├── Vector Storage (Qdrant DB)
│   ├── knowledge_base   — transcript chunks
│   └── knowledge_notes  — generated notes
├── Notes Agents (LangChain pipeline)
│   ├── main_ideas_filter_agent  — scores & selects top chunks
│   ├── summary_agent            — extracts summary, key ideas, checklist
│   ├── tagging_agent            — calls Ollama LLM for contextual tags
│   └── store_note_agent         — persists note in Qdrant
└── API Access (FastAPI)
```

## Prerequisites

- Python 3.10+
- FFmpeg (required by yt-dlp and Whisper)
  - **Windows**: `choco install ffmpeg` or download from https://ffmpeg.org
  - **macOS**: `brew install ffmpeg`
  - **Linux**: `sudo apt-get install ffmpeg`
- Qdrant (can run locally or use the provided Docker setup)
- **Ollama** (required for LLM-based note tagging)
  - Download and install from https://ollama.com
  - Pull the tagging model: `ollama pull llama3.2:3b`
  - Ollama must be running when the server starts (`ollama serve`)
  - If Ollama is unavailable the tagging agent falls back to heuristic keyword extraction automatically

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

- **OLLAMA_BASE_URL**: Ollama server URL (default: `http://localhost:11434`)

- **OLLAMA_TAGGING_MODEL**: Model used for tag generation (default: `llama3.2:3b`)

- **NOTES_MAX_TAGS**: Maximum number of tags per note (default: `5`)

- **NOTES_MAX_KEY_IDEAS**: Maximum key ideas extracted per note (default: `10`)

- **NOTES_MAX_CHECKLIST_ITEMS**: Maximum checklist items per note (default: `10`)

- **NOTES_MAIN_CHUNKS_LIMIT**: Number of top-scored chunks passed to the summary agent (default: `15`)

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

### Notes Agents

**Generate notes for a task** (uses in-memory result, called automatically after transcription):
```bash
POST /api/v1/notes/generate/{task_id}
```

**Generate notes from stored chunks** (for tasks completed in a previous session):
```bash
POST /api/v1/notes/generate-from-chunks/{task_id}
```

**List all notes**:
```bash
GET /api/v1/notes
```

**Semantic search over notes**:
```bash
GET /api/v1/notes/search?query=productivity+habits&limit=5
```

**Example note response**:
```json
{
  "note_id": "3fa85f64-5717-4562-b3fc-2c963f66afa6",
  "task_id": "550e8400-e29b-41d4-a716-446655440000",
  "title": "How to Build Better Habits",
  "summary": "The video explores the science of habit formation...",
  "key_ideas": ["Small repeated actions compound over time", "..."],
  "checklist": ["Start with a two-minute version of the habit", "..."],
  "tags": ["productivity", "mindset", "self-improvement"],
  "related_note_ids": ["note_id_2", "note_id_5"],
  "created_at": "2026-03-20T10:00:00"
}
```

### Chat / Q&A (RAG)

**Ask questions and get answers grounded in your knowledge base**:
```bash
POST /api/v1/chat
Content-Type: application/json

{
  "query": "What are the main principles for building better habits?",
  "top_k": 5
}
```

**Response**:
```json
{
  "query": "What are the main principles for building better habits?",
  "answer": "Based on the knowledge base, the main principles for building better habits include: 1) Start with small, two-minute versions of the habit to reduce friction, 2) Stack new habits onto existing routines using habit stacking, 3) Focus on the identity shift rather than just the outcome...",
  "context_notes": [
    {
      "note_id": "3fa85f64-5717-4562-b3fc-2c963f66afa6",
      "note_title": "How to Build Better Habits",
      "video_name": "Atomic Habits - Building Better Habits Explained",
      "task_id": "550e8400-e29b-41d4-a716-446655440000",
      "relevance_score": 0.92,
      "source": "Atomic Habits - Building Better Habits Explained | note_id: 3fa85f64-5717-4562-b3fc-2c963f66afa6"
    },
    {
      "note_id": "a1b2c3d4-e5f6-4g7h-i8jk-9l0m1n2o3p4q",
      "note_title": "Habit Formation and Neural Plasticity",
      "video_name": "The Neuroscience of Habit Formation",
      "task_id": "550e8400-e29b-41d4-a716-446655440001",
      "relevance_score": 0.78,
      "source": "The Neuroscience of Habit Formation | note_id: a1b2c3d4-e5f6-4g7h-i8jk-9l0m1n2o3p4q"
    }
  ],
  "context_count": 2
}
```

**How it works**:
1. Your question is embedded using the same sentence-transformers model as stored notes
2. Semantic search retrieves the top-K most relevant notes from the knowledge base (minimum relevance score: 0.55)
3. Retrieved notes are formatted with source attribution and passed to Ollama LLM with a system prompt
4. The LLM generates an answer grounded in the retrieved context with explicit source citations
5. Response includes both the answer and metadata about which notes were used as sources

Query parameters:
- `query` (required): Your question text
- `top_k` (optional): Number of notes to retrieve (default: 5, max: 20)

## Notes Agent Pipeline

The notes agent system is a sophisticated multi-stage LangChain pipeline that automatically transforms transcribed content into structured, actionable notes. All agents are powered by a local Ollama LLM (`llama3.2:3b`) with intelligent fallbacks.

### Agent Stages

#### 1. **Main Ideas Filter Agent**
- **Purpose**: Intelligently selects the most important chunks from the transcription
- **Logic**: 
  - Scores each chunk based on keyword density, semantic importance, and length
  - Uses Ollama LLM to rank chunks by relevance (or heuristic scoring if Ollama unavailable)
  - Selects top-N chunks (configurable via `NOTES_MAIN_CHUNKS_LIMIT`, default: 15)
- **Output**: Ordered list of high-value chunks

#### 2. **Summary Agent**
- **Purpose**: Extracts structured content from selected chunks
- **Generates**:
  - `summary`: Comprehensive overview of the content (1-3 paragraphs)
  - `key_ideas`: List of core concepts (max: `NOTES_MAX_KEY_IDEAS`, default: 10)
  - `checklist`: Actionable items or steps (max: `NOTES_MAX_CHECKLIST_ITEMS`, default: 10)
- **LLM Prompt**: Instructs Ollama to output valid JSON with these three fields
- **Parsing**: Robust multi-position JSON extraction with fallback heuristics
- **Output**: Structured note content (JSON parsed response)

#### 3. **Tagging Agent**
- **Purpose**: Generates contextual tags for semantic organization
- **Logic**:
  - Sends the note summary and key ideas to Ollama LLM
  - LLM infers relevant tags based on content context (not just frequency)
  - Limits tag count (configurable via `NOTES_MAX_TAGS`, default: 5)
  - Finds preliminary related-note candidates from semantic similarity
- **Fallback**: If Ollama is unavailable, uses keyword extraction from title and key ideas
- **Output**: Tags + preliminary related note candidate IDs

#### 4. **Store Note Agent**
- **Purpose**: Persists the final note
- **Operations**:
  - Generates unique `note_id` (UUID)
  - Creates embedding vector from note content
  - Stores in `knowledge_notes` Qdrant collection as a point
  - Stores note payload for later link normalization by Link Manager Service
  - Logs execution with task_id, video name, and note metrics
- **Payload Structure**:
  ```json
  {
    "note_id": "uuid",
    "task_id": "uuid",
    "title": "video_title",
    "summary": "...",
    "key_ideas": ["..."],
    "checklist": ["..."],
    "tags": ["..."],
    "related_note_ids": ["note_id_1", "note_id_2"],
    "created_at": "2026-03-20T10:00:00"
  }
  ```

### Pipeline Orchestration

```
Input: Task ID + Transcription Chunks
  ↓
[1] Main Ideas Filter Agent
  ├─ Score & rank chunks by importance
  └─ Select top-N chunks
  ↓
[2] Summary Agent
  ├─ Call Ollama with JSON schema prompt
  ├─ Extract: summary, key_ideas, checklist
  └─ Parse JSON with fallback heuristics
  ↓
[3] Tagging Agent
  ├─ Call Ollama to infer semantic tags
  └─ Produce tags + preliminary related candidates
  ↓
[4] Store Note Agent
  ├─ Create vector embedding
  ├─ Upsert note to Qdrant
  └─ Log execution metrics
  ↓
[5] Link Manager Service
  ├─ Find semantic candidates from Qdrant vectors
  ├─ Re-rank candidates with Ollama by topical relatedness
  ├─ Apply similarity threshold + max 5 links
  └─ Write bidirectional `related_note_ids`
  ↓
Output: NoteRecord (note_id, summary, tags, relationships)
```

### Error Handling & Fallbacks

**Ollama Unavailable**:
- Summary Agent → Falls back to rule-based chunking of content
- Tagging Agent → Uses keyword extraction from title + key ideas
- Chat service → Still operable with semantic search (no LLM-based answering)

**JSON Parsing Failures**:
- Attempts extraction from multiple positions in Ollama response
- Tries plain JSON without markdown fencing
- Falls back to heuristic field detection (regex patterns)
- Logs detailed warnings for monitoring

**Link Manager (for related notes)**:
- Uses vector similarity to build candidate pool
- Uses Ollama LLM to re-rank candidates by topic fit
- Applies minimum similarity threshold to reduce noise (default: 0.55)
- Enforces maximum links per note (default: 5)
- Falls back to similarity order if LLM output is invalid or unavailable

### Execution Logging

Each agent stage logs structured metrics:

```
[notes_agent.filter] start task_id=550e8400 video="Atomic Habits" count=42
[notes_agent.filter] complete task_id=550e8400 video="Atomic Habits" selected=15
[notes_agent.summary] start task_id=550e8400 video="Atomic Habits"
[notes_agent.summary] complete task_id=550e8400 video="Atomic Habits" ideas=8 checklist=7
[notes_agent.tagging] start task_id=550e8400 video="Atomic Habits" note_id=3fa85f64
[notes_agent.tagging] complete task_id=550e8400 video="Atomic Habits" tags=5 related_notes=3
[notes_agent.store] complete task_id=550e8400 video="Atomic Habits" note_id=3fa85f64
```

These logs enable:
- Per-agent performance monitoring
- Debugging pipeline failures
- Tracking which notes were generated from which videos
- Correlating agent output metrics with quality

### Configuration

Key settings for tuning agent behavior:

| Setting | Default | Purpose |
|---------|---------|---------|
| `NOTES_MAIN_CHUNKS_LIMIT` | 15 | Chunks passed to summary agent |
| `NOTES_MAX_KEY_IDEAS` | 10 | Limit on key ideas per note |
| `NOTES_MAX_CHECKLIST_ITEMS` | 10 | Limit on checklist items per note |
| `NOTES_MAX_TAGS` | 5 | Limit on tags per note |
| `NOTES_RELATED_LIMIT` | 5 | Max related notes to link |
| `NOTES_RELATED_MIN_SCORE` | 0.55 | Minimum candidate similarity for note linking |
| `OLLAMA_TAGGING_MODEL` | llama3.2:3b | LLM for agents |
| `OLLAMA_BASE_URL` | http://localhost:11434 | Ollama endpoint |

## Link Manager Service

The Link Manager Service manages semantic relationships between all notes in the knowledge base. It uses a two-step approach: vector search to retrieve candidate notes, then Ollama LLM re-ranking to keep only topically relevant links.

### Capabilities

1. **Rebuild All Links** (`rebuild_all_links()`)
  - Scans the entire notes collection
  - For each note, finds semantically similar candidate notes using embedding search
  - Uses LLM to select the best topic matches from the candidate pool
  - Updates bidirectional links (note links to related, and related notes link back)
  - Applies relevance threshold (0.55 cosine similarity by default)
  - Limits links per note to 5 (configurable via `NOTES_RELATED_LIMIT`)
  - Returns statistics: total_notes, links_created, errors
  - Useful for: bulk operations, rebuilding consistency after manual edits

2. **Find and Link Single Note** (`find_and_link_note(note_id)`)
  - Finds related notes for a specific note by UUID
  - Updates the note's `related_note_ids` array
  - Updates all related notes with backlinks
  - Returns: status, note_id, links_found, related_note_ids
  - Useful for: linking newly imported notes, fixing individual note relationships

### Linking Algorithm

```
For each note:
  1. Extract summary text
  2. Encode summary using sentence-transformers
  3. Query Qdrant for candidate similar notes (higher candidate limit)
  4. Filter results:
     - Exclude the note itself
     - Apply score threshold (>= 0.55)
  5. Send candidates to Ollama for topical re-ranking
  6. Keep up to NOTES_RELATED_LIMIT (5) selected note IDs
  7. Update related_note_ids in the note
  8. For each related note:
     - Fetch its current related_note_ids
     - Add this note to the list (if not already linked)
     - Upsert back to Qdrant
  9. If LLM fails, fall back to similarity-order candidates
```

### Execution Logging

Link Manager logs all operations with structured metrics:

```
[link_manager] start rebuilding all note links
[link_manager] found 3 related notes for note_id=abc123 (threshold=0.55, llm_rerank=True)
[link_manager] updated note_id=abc123 with 3 related notes
[link_manager] back-linked note_id=def456 -> note_id=abc123
[link_manager] completed: total_notes=42 links_created=127 errors=0
```

### Usage Example

```python
from app.services.link_manager_service import LinkManagerService
from app.services.qdrant_service import QdrantService

# Initialize
qdrant = QdrantService(db_path="./data/qdrant")
link_mgr = LinkManagerService(qdrant, notes_collection_name="knowledge_notes")

# Rebuild all links (after bulk import or when consistency is unclear)
result = link_mgr.rebuild_all_links()
print(f"Processed {result['total_notes']} notes, created {result['links_created']} links")

# Link a single newly imported note
result = link_mgr.find_and_link_note(note_id="550e8400-e29b-41d4-a716-446655440000")
print(f"Found {result['links_found']} related notes for this note")
```

## Example Usage

### curl Examples

```bash
# Ask a question
curl -X POST http://localhost:8000/api/v1/chat \
  -H "Content-Type: application/json" \
  -d '{
    "query": "How do you build better habits?",
    "top_k": 3
  }'

# Semantic search over notes
curl "http://localhost:8000/api/v1/notes/search?query=productivity&limit=5"

# List all notes
curl http://localhost:8000/api/v1/notes
```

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
│   │   ├── task_manager.py        # Task orchestration + JSON persistence
│   │   ├── notes_agent_service.py # LangChain notes pipeline (Ollama tagging)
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
│   └── tasks.json                 # Persistent task registry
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

## Ollama Setup

Ollama is used by both:
- the tagging agent (context-aware note tags)
- the Link Manager Service (topic-aware re-ranking of related-note candidates)

1. **Install Ollama**: https://ollama.com

2. **Pull the model**:
```bash
ollama pull llama3.2:3b
```

3. **Start the Ollama service** (if not already running as a background service):
```bash
ollama serve
```

4. **Verify it is running**:
```bash
curl http://localhost:11434/api/tags
```

To use a different model, set `OLLAMA_TAGGING_MODEL` in your `.env` file. Any model available via `ollama list` can be used.

> **Fallback behaviour**: if Ollama is unreachable, tagging falls back to rule-based keyword extraction and Link Manager falls back to vector-similarity ordering. Notes are still stored and links are still generated.

## Next Steps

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
