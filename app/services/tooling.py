from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass
from typing import Any, Awaitable, Callable

from pydantic import BaseModel, ValidationError

from app.config import Settings
from app.schemas import (
    CRMToolArguments,
    CalendarToolArguments,
    CalculatorToolArguments,
    CatalogToolArguments,
    ToolCall,
    ToolDefinition,
    ToolExecution,
)


@dataclass
class RegisteredTool:
    name: str
    description: str
    schema: type[BaseModel]
    handler: Callable[[BaseModel], Awaitable[Any]]
    cacheable: bool = False
    # Remote tools (network, external MCP servers) need longer than the local
    # default; None falls back to settings.tool_timeout_seconds.
    timeout_seconds: float | None = None


class ToolOrchestrator:
    def __init__(self, settings: Settings, tools: list[RegisteredTool]) -> None:
        self.settings = settings
        self._tools = {tool.name: tool for tool in tools}
        self._cache: dict[str, tuple[float, Any]] = {}

    def definitions(self) -> list[ToolDefinition]:
        return [
            ToolDefinition(name=tool.name, description=tool.description, json_schema=tool.schema.model_json_schema())
            for tool in self._tools.values()
        ]

    async def execute_many(self, calls: list[ToolCall]) -> list[ToolExecution]:
        if not calls:
            return []
        results = await asyncio.gather(*(self.execute(call) for call in calls))
        return list(results)

    async def execute(self, call: ToolCall) -> ToolExecution:
        tool = self._tools.get(call.name)
        if tool is None:
            return ToolExecution(name=call.name, arguments=call.arguments, ok=False, error="Unknown tool")

        cache_key = f"{call.name}:{json.dumps(call.arguments, sort_keys=True)}"
        if tool.cacheable:
            cached = self._cache.get(cache_key)
            if cached and cached[0] > time.time():
                return ToolExecution(name=call.name, arguments=call.arguments, result=cached[1])

        try:
            validated = tool.schema.model_validate(call.arguments)
        except ValidationError as exc:
            return ToolExecution(name=call.name, arguments=call.arguments, ok=False, error=str(exc))

        timeout = tool.timeout_seconds or self.settings.tool_timeout_seconds
        try:
            result = await asyncio.wait_for(tool.handler(validated), timeout=timeout)
        except Exception as exc:
            return ToolExecution(name=call.name, arguments=call.arguments, ok=False, error=str(exc))

        if tool.cacheable:
            self._cache[cache_key] = (time.time() + self.settings.read_tool_cache_ttl_seconds, result)
        return ToolExecution(name=call.name, arguments=validated.model_dump(exclude_none=True), result=result)


def build_tool_orchestrator(
    settings: Settings,
    crm_service,
    calendar_service,
    catalog_service,
    calculator_service,
    extra_tools: list[RegisteredTool] | None = None,
) -> ToolOrchestrator:
    async def handle_crm(arguments: CRMToolArguments) -> Any:
        if arguments.action == "get":
            return (await crm_service.get_customer(arguments.user_id)) or {"status": "missing"}
        if arguments.action == "upsert":
            return await crm_service.upsert_customer(**arguments.model_dump(exclude={"action"}, exclude_none=True))
        return await crm_service.append_note(arguments.user_id, arguments.notes or "")

    async def handle_calendar(arguments: CalendarToolArguments) -> Any:
        if arguments.action == "list":
            return await calendar_service.list_for_user(arguments.user_id)
        if not arguments.service_name or not arguments.appointment_date:
            raise ValueError("Booking requires service_name and appointment_date")
        return await calendar_service.book(
            user_id=arguments.user_id,
            service_name=arguments.service_name,
            appointment_date=arguments.appointment_date,
            notes=arguments.notes,
        )

    async def handle_catalog(arguments: CatalogToolArguments) -> Any:
        return await catalog_service.search(arguments.query, arguments.limit)

    async def handle_calculator(arguments: CalculatorToolArguments) -> Any:
        result = calculator_service.evaluate(arguments.expression)
        return {"expression": arguments.expression, "result": result}

    tools = [
        RegisteredTool(
            name="crm_tool",
            description="Get or update a customer's remembered details and notes using a user_id.",
            schema=CRMToolArguments,
            handler=handle_crm,
        ),
        RegisteredTool(
            name="calendar_tool",
            description="Book a dental appointment or list upcoming appointments for a user.",
            schema=CalendarToolArguments,
            handler=handle_calendar,
        ),
        RegisteredTool(
            name="catalog_tool",
            description="Search the clinic's treatment catalog, prices, durations, and summaries.",
            schema=CatalogToolArguments,
            handler=handle_catalog,
            cacheable=True,
        ),
        RegisteredTool(
            name="calculator_tool",
            description="Evaluate a math expression with basic arithmetic.",
            schema=CalculatorToolArguments,
            handler=handle_calculator,
            cacheable=True,
        ),
    ]
    # Tools discovered from external MCP servers are appended here, so the
    # planner and conversation manager treat local and remote tools alike.
    return ToolOrchestrator(settings=settings, tools=tools + list(extra_tools or []))
