from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import ValidationError

from app.config import get_settings
from app.schemas import ChatRequest, ReindexResponse
from app.services.calendar import CalendarService
from app.services.calculator import CalculatorService
from app.services.catalog import CatalogService
from app.services.conversation import ConversationManager
from app.services.crm import CRMService
from app.services.llm import create_llm_engine
from app.services.mcp_client import MCPToolClient
from app.services.planner import ConversationPlanner
from app.services.rag import Retriever
from app.services.session_store import SessionStore
from app.services.tooling import build_tool_orchestrator
from app.tools.mcp_server import configure_mcp_services, mcp


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    settings.documents_dir.mkdir(parents=True, exist_ok=True)
    settings.index_dir.mkdir(parents=True, exist_ok=True)

    session_store = SessionStore()
    crm_service = CRMService(str(settings.crm_db_path))
    calendar_service = CalendarService(str(settings.tools_db_path))
    catalog_service = CatalogService(str(settings.tools_db_path))
    calculator_service = CalculatorService()
    retriever = Retriever(settings)

    await crm_service.init()
    await calendar_service.init()
    await catalog_service.init()
    await retriever.ensure_index()

    # Outbound MCP: launch external servers and adopt their tools. A server
    # that will not start is skipped rather than blocking startup.
    mcp_client = MCPToolClient(settings)
    remote_tools = await mcp_client.start()

    llm_engine = create_llm_engine(settings)
    # LLM planning costs an extra provider call per turn; the heuristic router
    # handles the same routing offline. Opt in with USE_LLM_PLANNER=1.
    planner = ConversationPlanner(llm_engine=llm_engine if settings.use_llm_planner else None)
    tool_orchestrator = build_tool_orchestrator(
        settings=settings,
        crm_service=crm_service,
        calendar_service=calendar_service,
        catalog_service=catalog_service,
        calculator_service=calculator_service,
        extra_tools=remote_tools,
    )
    configure_mcp_services(
        crm_service=crm_service,
        calendar_service=calendar_service,
        catalog_service=catalog_service,
        calculator_service=calculator_service,
    )

    app.state.manager = ConversationManager(
        settings=settings,
        session_store=session_store,
        retriever=retriever,
        crm_service=crm_service,
        tool_orchestrator=tool_orchestrator,
        planner=planner,
        llm_engine=llm_engine,
    )
    app.state.retriever = retriever
    app.state.tool_orchestrator = tool_orchestrator
    app.state.crm_service = crm_service
    app.state.mcp_client = mcp_client

    try:
        async with mcp.session_manager.run():
            yield
    finally:
        await mcp_client.aclose()


app = FastAPI(title=get_settings().app_name, lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["Mcp-Session-Id"],
)
app.mount("/mcp", mcp.streamable_http_app())


@app.get("/")
async def index() -> FileResponse:
    return FileResponse("app/static/index.html")


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/tools")
async def tools() -> list[dict]:
    return [definition.model_dump() for definition in app.state.tool_orchestrator.definitions()]


@app.get("/api/profile/{user_id}")
async def profile(user_id: str) -> dict:
    result = await app.state.crm_service.get_customer(user_id)
    return {"profile": result.model_dump(mode="json") if result else None}


@app.post("/api/reindex", response_model=ReindexResponse)
async def reindex() -> ReindexResponse:
    chunks_indexed = await app.state.retriever.rebuild()
    return ReindexResponse(status="ok", chunks_indexed=chunks_indexed)


@app.websocket("/ws/chat")
async def chat_socket(websocket: WebSocket) -> None:
    await websocket.accept()
    try:
        while True:
            try:
                payload = ChatRequest.model_validate_json(await websocket.receive_text())
                await websocket.send_json({"event": "ack", "session_id": payload.session_id, "user_id": payload.user_id})
                async for event in app.state.manager.stream(payload):
                    await websocket.send_json(event)
            except ValidationError as exc:
                await websocket.send_json({"event": "error", "message": str(exc)})
            except Exception as exc:
                await websocket.send_json({"event": "error", "message": str(exc)})
    except WebSocketDisconnect:
        return
