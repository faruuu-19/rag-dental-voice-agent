from __future__ import annotations

from contextlib import asynccontextmanager

from assistant_ext.schemas import CRMToolArguments, CalendarToolArguments, CalculatorToolArguments, CatalogToolArguments

try:
    from mcp.server.fastmcp import FastMCP
except Exception:  # pragma: no cover - fallback for environments without the MCP package
    FastMCP = None


if FastMCP is not None:
    mcp = FastMCP("SmileCare Dental Tools", json_response=True, streamable_http_path="/")
else:
    class _DummySessionManager:
        @asynccontextmanager
        async def run(self):
            yield

    class _DummyMCP:
        def __init__(self, name: str) -> None:
            self.name = name
            self.session_manager = _DummySessionManager()

        def tool(self):
            def decorator(func):
                return func

            return decorator

        def streamable_http_app(self):
            async def app(scope, receive, send):
                if scope["type"] != "http":
                    return
                body = b'{"error":"MCP package not installed. Install dependencies or use Docker."}'
                await send(
                    {
                        "type": "http.response.start",
                        "status": 503,
                        "headers": [(b"content-type", b"application/json")],
                    }
                )
                await send({"type": "http.response.body", "body": body})

            return app

    mcp = _DummyMCP("SmileCare Dental Tools")

_services: dict[str, object] = {}


def configure_mcp_services(*, crm_service, calendar_service, catalog_service, calculator_service) -> None:
    _services["crm"] = crm_service
    _services["calendar"] = calendar_service
    _services["catalog"] = catalog_service
    _services["calculator"] = calculator_service


def _required(name: str):
    service = _services.get(name)
    if service is None:
        raise RuntimeError(f"{name} service is not configured")
    return service


@mcp.tool()
async def crm_tool(arguments: CRMToolArguments) -> dict:
    """Get or update a remembered customer profile."""
    service = _required("crm")
    if arguments.action == "get":
        result = await service.get_customer(arguments.user_id)
        return {"profile": result.model_dump(mode="json") if result else None}
    if arguments.action == "upsert":
        result = await service.upsert_customer(**arguments.model_dump(exclude={"action"}, exclude_none=True))
        return {"profile": result.model_dump(mode="json")}
    result = await service.append_note(arguments.user_id, arguments.notes or "")
    return {"profile": result.model_dump(mode="json")}


@mcp.tool()
async def calendar_tool(arguments: CalendarToolArguments) -> dict:
    """Book or list customer appointments."""
    service = _required("calendar")
    if arguments.action == "list":
        events = await service.list_for_user(arguments.user_id)
        return {"appointments": [event.model_dump(mode="json") for event in events]}
    if not arguments.service_name or not arguments.appointment_date:
        raise ValueError("Booking requires service_name and appointment_date")
    event = await service.book(arguments.user_id, arguments.service_name, arguments.appointment_date, arguments.notes)
    return {"appointment": event.model_dump(mode="json")}


@mcp.tool()
async def catalog_tool(arguments: CatalogToolArguments) -> dict:
    """Search the clinic service catalog."""
    service = _required("catalog")
    return {"matches": await service.search(arguments.query, arguments.limit)}


@mcp.tool()
async def calculator_tool(arguments: CalculatorToolArguments) -> dict:
    """Evaluate a math expression."""
    service = _required("calculator")
    return {"expression": arguments.expression, "result": service.evaluate(arguments.expression)}
