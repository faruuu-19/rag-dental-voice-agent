"""Consume third-party MCP servers as first-class tools.

The clinic's own tools are local Python services. This module is the other
direction: it launches external MCP servers, discovers whatever tools they
advertise, and adapts them into the same `RegisteredTool` shape the local tool
orchestrator already understands — so the planner and conversation manager need
no knowledge of where a tool physically lives.
"""

from __future__ import annotations

import asyncio
import json
import sys
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, Field, create_model

from app.config import Settings
from app.services.tooling import RegisteredTool


@dataclass(frozen=True)
class MCPServerSpec:
    name: str
    command: str
    args: list[str] = field(default_factory=list)


# Servers that can be enabled by name via MCP_CLIENT_SERVERS.
BUILTIN_SERVERS: dict[str, MCPServerSpec] = {
    "fetch": MCPServerSpec(name="fetch", command=sys.executable, args=["-m", "mcp_server_fetch"]),
}

_JSON_TYPES: dict[str, Any] = {
    "string": str,
    "integer": int,
    "number": float,
    "boolean": bool,
    "array": list,
    "object": dict,
}


def _model_from_json_schema(model_name: str, schema: dict) -> type[BaseModel]:
    """Build a Pydantic model from an MCP tool's advertised JSON schema.

    The orchestrator validates arguments against a Pydantic class, so remote
    tools need one synthesised at discovery time.
    """
    properties = (schema or {}).get("properties", {}) or {}
    required = set((schema or {}).get("required", []) or [])

    fields: dict[str, tuple[Any, Any]] = {}
    for prop_name, prop_schema in properties.items():
        prop_type = _JSON_TYPES.get((prop_schema or {}).get("type"), str)
        description = (prop_schema or {}).get("description")
        if prop_name in required:
            fields[prop_name] = (prop_type, Field(..., description=description))
        else:
            fields[prop_name] = (prop_type | None, Field(default=None, description=description))

    if not fields:  # tool takes no arguments
        return create_model(model_name)
    return create_model(model_name, **fields)


class MCPToolClient:
    """Holds long-lived sessions to external MCP servers."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._stack = AsyncExitStack()
        self._sessions: dict[str, Any] = {}
        self._lock = asyncio.Lock()
        self.connected: list[str] = []
        self.failed: dict[str, str] = {}

    def _specs(self) -> list[MCPServerSpec]:
        names = [n.strip() for n in (self.settings.mcp_client_servers or "").split(",") if n.strip()]
        return [BUILTIN_SERVERS[n] for n in names if n in BUILTIN_SERVERS]

    async def start(self) -> list[RegisteredTool]:
        """Launch configured servers and return their tools, adapted.

        A server that fails to start is recorded and skipped: an external
        dependency being unavailable must not stop the app from booting.
        """
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        registered: list[RegisteredTool] = []
        for spec in self._specs():
            try:
                params = StdioServerParameters(command=spec.command, args=spec.args)
                read, write = await self._stack.enter_async_context(stdio_client(params))
                session = await self._stack.enter_async_context(ClientSession(read, write))
                await session.initialize()
                tools = (await session.list_tools()).tools
            except Exception as exc:
                self.failed[spec.name] = str(exc)[:200]
                continue

            self._sessions[spec.name] = session
            self.connected.append(spec.name)
            for tool in tools:
                registered.append(self._adapt(spec.name, tool))
        return registered

    def _adapt(self, server_name: str, tool: Any) -> RegisteredTool:
        # Namespaced so a remote tool can never shadow a local clinic tool,
        # without producing "fetch_fetch" when the names already agree.
        public_name = tool.name if tool.name == server_name else f"{server_name}_{tool.name}"
        model = _model_from_json_schema(f"{public_name}_args", tool.inputSchema or {})

        async def handler(arguments: BaseModel, _server=server_name, _tool=tool.name) -> Any:
            return await self.call(_server, _tool, arguments.model_dump(exclude_none=True))

        return RegisteredTool(
            name=public_name,
            description=f"[via MCP:{server_name}] {tool.description or tool.name}",
            schema=model,
            handler=handler,
            cacheable=True,
            timeout_seconds=self.settings.mcp_client_timeout_seconds,
        )

    async def call(self, server_name: str, tool_name: str, arguments: dict) -> Any:
        session = self._sessions.get(server_name)
        if session is None:
            raise RuntimeError(f"MCP server '{server_name}' is not connected")

        async with self._lock:  # one in-flight request per stdio session
            result = await asyncio.wait_for(
                session.call_tool(tool_name, arguments),
                timeout=self.settings.mcp_client_timeout_seconds,
            )

        if getattr(result, "isError", False):
            raise RuntimeError(_text_of(result) or "MCP tool call failed")

        text = _text_of(result)
        try:
            return json.loads(text)
        except (json.JSONDecodeError, TypeError):
            return {"text": text}

    async def aclose(self) -> None:
        await self._stack.aclose()
        self._sessions.clear()


def _text_of(result: Any) -> str:
    parts = [getattr(block, "text", "") for block in (getattr(result, "content", None) or [])]
    return "\n".join(p for p in parts if p).strip()
