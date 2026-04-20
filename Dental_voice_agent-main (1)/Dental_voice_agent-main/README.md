# SmileCare Conversational AI with RAG and MCP Tools

Group members: add your names and registration numbers here before submission.

## Business Use Case

This project extends the original SmileCare Dental Clinic voice assistant into a grounded, tool-enabled conversational system. The assistant still supports the original workflows for appointment booking, cancellation, rescheduling, clinic information, browser chat, voice input, and voice replies, but it now also uses retrieval-augmented generation and persistent tools to answer document-based questions and remember returning patients.

RAG adds value because dental support conversations often depend on clinic policies, insurance notes, aftercare sheets, service descriptions, and FAQs rather than free-form chit-chat. Tool calling adds value because some actions should be handled with structured data instead of pure text generation. In this system, the CRM tool remembers a patient profile across chats, the calendar tool stores appointments, the catalog tool searches treatment prices and durations, and the calculator tool handles arithmetic safely.

## Architecture Diagram

![Architecture](docs/architecture.svg)

High-level flow:

- `frontend/index.html`: browser UI for text chat, microphone capture, streamed assistant text, and optional voice playback
- `main.py`: FastAPI app exposing REST, WebSocket, and mounted MCP routes
- `conversation_manager.py`: original deterministic state machine for booking, cancellation, rescheduling, and general dialogue routing
- `assistant_ext/runtime.py`: new RAG + tools runtime for general questions
- `assistant_ext/rag.py`: chunk retrieval and local vector index
- `assistant_ext/crm.py`, `calendar.py`, `catalog.py`, `calculator.py`: persistent tool implementations
- `assistant_ext/tools/mcp_server.py`: MCP exposure for the same tool set
- `asr_engine.py` and `tts_engine.py`: original voice input and voice output path
- `llm_engine.py`: original Ollama-backed local LLM adapter

The original state-machine path is preserved for operational safety in scheduling tasks. General informational turns now pass through the RAG/tool runtime, which can retrieve relevant document chunks, call tools asynchronously, and then synthesize a grounded answer.

## Model Selection

The integrated system keeps the original local model choice:

- Primary LLM runtime: Ollama
- Default model: `qwen2.5:1.5b`
- Inference mode: local CPU-friendly quantized inference through Ollama
- General-response mode: prompt-based generation for contextual and grounded informational turns
- Deterministic workflow mode: booking, cancellation, rescheduling, and contact updates remain state-machine controlled

Why this model:

- small enough for CPU-only local execution
- fast enough for interactive streaming
- good fit for short operational assistant replies
- already used successfully in the previous assignment

Existing benchmark numbers from the original project:

- Overall average `/chat` latency from `benchmark.py`: `0.149 s`
- Deterministic workflow turns: typically `0.001 s` to `0.003 s`
- Most expensive original general prompt in the previous benchmark set: about `1.181 s` average

Integrated fallback-mode RAG/tool benchmark from this workspace:

- Retrieval latency from `scripts/benchmark_rag_tools.py`: `1.22 ms`
- Tool latency: `4.16 ms`
- End-to-end grounded reply latency: `31.62 ms`

## Document Collection

The repository includes a local corpus of `60` SmileCare-specific markdown documents in `data/documents`. The corpus is synthetic but domain-relevant and was built for the assignment domain:

- treatment descriptions
- clinic policies
- insurance explanations
- aftercare sheets
- FAQs
- office operations and logistics

RAG pipeline details:

- Document count: `60`
- File format: markdown
- Chunking strategy: `180` words per chunk with `30` words overlap
- Embedding model: `sentence-transformers/all-MiniLM-L6-v2`
- Fallback mode: lexical + hashed embedding retrieval when the embedding model is unavailable
- Vector store: local NumPy embedding matrix plus JSON chunk metadata in `data/index`
- Similarity: normalized vector dot product with a lightweight lexical boost
- Retrieval parameter: top-`4`

Rebuild commands:

```bash
python scripts/generate_sample_documents.py
python scripts/build_index.py
```

## Tools Description

The assistant exposes four tools. The same tool implementations are used in the chat runtime and are also mounted over MCP at `/mcp`.

### 1. CRM Tool

- Tool name: `crm_tool`
- Purpose: remember a patient profile across chats
- Main fields:
  - `action`: `get`, `upsert`, or `note`
  - `user_id`: persistent profile identifier carried by the client session
  - optional `full_name`, `email`, `phone`, `preferred_time`, `notes`
- Example call:

```json
{
  "name": "crm_tool",
  "arguments": {
    "action": "upsert",
    "user_id": "9c2f-profile",
    "full_name": "Sana Malik",
    "preferred_time": "morning"
  }
}
```

### 2. Calendar Tool

- Tool name: `calendar_tool`
- Purpose: store or list appointments in persistent SQLite storage
- Main fields:
  - `action`: `book` or `list`
  - `user_id`
  - optional `service_name`
  - optional `appointment_date`
  - optional `notes`
- Example call:

```json
{
  "name": "calendar_tool",
  "arguments": {
    "action": "book",
    "user_id": "9c2f-profile",
    "service_name": "Routine cleaning",
    "appointment_date": "2026-05-06 10:30"
  }
}
```

### 3. Catalog Tool

- Tool name: `catalog_tool`
- Purpose: search the local service catalog for prices, duration, and summaries
- Main fields:
  - `query`
  - `limit`
- Example call:

```json
{
  "name": "catalog_tool",
  "arguments": {
    "query": "root canal price",
    "limit": 3
  }
}
```

### 4. Calculator Tool

- Tool name: `calculator_tool`
- Purpose: evaluate arithmetic safely with AST-based validation
- Main fields:
  - `expression`
- Example call:

```json
{
  "name": "calculator_tool",
  "arguments": {
    "expression": "(450 + 120) * 0.8"
  }
}
```

Tool schemas can also be inspected from:

- `GET /api/tools`

## Real-Time Optimisation

The system preserves the original real-time behavior and adds a few optimisations for RAG and tools:

- WebSocket streaming is still used for incremental assistant output
- voice capture and transcription remain asynchronous
- retrieval runs from a local in-memory embedding matrix
- tool calls are executed concurrently with `asyncio.gather`
- read-heavy tool results are cached with a TTL
- query embeddings are cached in memory
- retrieved chunks are truncated before prompt construction
- scheduling flows stay deterministic and do not wait on RAG when not needed
- the mounted MCP server shares the same local tool implementations, avoiding duplicated code paths

Relevant benchmark scripts:

```bash
python benchmark.py
python scripts/benchmark_rag_tools.py
python stress_test.py
python audio_stress_test.py
python voice_benchmark.py
```

## Setup Instructions

### Local Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python scripts/generate_sample_documents.py
python scripts/build_index.py
ollama serve
python -m uvicorn main:app --reload
```

Optional voice dependencies:

```bash
pip install -r requirements-audio.txt
```

Optional environment variables:

```bash
set OLLAMA_BASE_URL=http://localhost:11434
set OLLAMA_MODEL=qwen2.5:1.5b
set USE_LLM_GENERAL=true
set RAG_TOP_K=4
set TTS_MODEL_PATH=C:\path\to\voice.onnx
set TTS_PIPER_BIN=C:\path\to\piper.exe
```

### Docker

```bash
docker compose up --build
```

Docker starts:

- FastAPI backend on `http://localhost:8000`
- Ollama on `http://localhost:11434`

The app rebuilds the RAG index on startup before serving requests.

## API and Tooling Endpoints

- `GET /health`
- `POST /sessions`
- `DELETE /sessions/{session_id}`
- `POST /chat`
- `GET /api/tools`
- `GET /api/profile/{profile_id}`
- `POST /api/reindex`
- `WS /ws/chat`
- `MCP /mcp`

## Known Limitations

- The document collection is synthetic and intended for coursework demonstration, not production patient use.
- The original intent detector is keyword-based, so certain phrases may still route into a deterministic scheduling flow before the general RAG path.
- Retrieval quality is strongest when `sentence-transformers` is installed; a lexical fallback is provided for lightweight environments.
- Voice output still depends on a locally configured Piper installation and model.
- The appointment store is persistent locally but is not connected to a real clinic database or calendar provider.
- Cloud deployment was not attempted in this workspace.

## Cloud Deployment

Cloud deployment was not attempted for this workspace submission. The project is containerized and can be adapted to Render, Cloud Run, or another free-tier service, but the default setup assumes local Ollama plus optional local audio tooling.

## Postman and Demo Assets

- Postman collection: `postman/SmileCare-Conversational-AI.postman_collection.json`
- Architecture image: `docs/architecture.svg`
- Demo audio file: `scripts/demo_booking.wav`

Suggested demo sequence:

1. Show a voice or text booking flow from the original assignment.
2. Ask a grounded clinic question such as whitening aftercare.
3. Save a patient preference, start a new session, and show that the CRM memory persists through `profile_id`.
4. Ask for a service price, list appointments, and show at least two tool uses.

If your instructor requires a public demo link, add the unlisted video URL here before submission.
