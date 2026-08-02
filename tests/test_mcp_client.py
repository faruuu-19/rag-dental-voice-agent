"""Unit coverage for the outbound MCP path.

These are pure-logic tests: schema synthesis, server-spec filtering, and planner
routing. They do not start an MCP server or send any MCP traffic — that lives in
`test_mcp_integration.py`.
"""

import pytest
from pydantic import ValidationError

from app.config import Settings
from app.services.mcp_client import BUILTIN_SERVERS, MCPToolClient, _model_from_json_schema
from app.services.planner import HeuristicPlanner


FETCH_SCHEMA = {
    "type": "object",
    "properties": {
        "url": {"type": "string", "description": "URL to fetch"},
        "max_length": {"type": "integer"},
        "raw": {"type": "boolean"},
    },
    "required": ["url"],
}


def test_builds_model_from_json_schema():
    model = _model_from_json_schema("fetch_args", FETCH_SCHEMA)
    parsed = model.model_validate({"url": "https://example.com", "max_length": 500})
    assert parsed.url == "https://example.com"
    assert parsed.max_length == 500
    assert parsed.raw is None


def test_required_fields_are_enforced():
    model = _model_from_json_schema("fetch_args", FETCH_SCHEMA)
    with pytest.raises(ValidationError):
        model.model_validate({"max_length": 100})


def test_schema_with_no_properties_is_valid():
    model = _model_from_json_schema("empty_args", {"type": "object"})
    assert model.model_validate({}) is not None


def test_unknown_server_names_are_ignored():
    settings = Settings(mcp_client_servers="fetch,does_not_exist")
    assert [s.name for s in MCPToolClient(settings)._specs()] == ["fetch"]


def test_outbound_mcp_can_be_disabled():
    assert MCPToolClient(Settings(mcp_client_servers=""))._specs() == []


def test_fetch_server_is_registered():
    assert "fetch" in BUILTIN_SERVERS


@pytest.mark.parametrize(
    "message,url",
    [
        ("Summarise this page for me: https://example.com", "https://example.com"),
        ("check http://clinic.test/pricing please", "http://clinic.test/pricing"),
        ("see https://example.com/page.", "https://example.com/page"),  # trailing stop trimmed
    ],
)
def test_urls_route_to_the_external_fetch_tool(message, url):
    plan = HeuristicPlanner().plan(message=message, user_id="u1")
    fetch_calls = [c for c in plan.tool_calls if c.name == "fetch"]
    assert fetch_calls, f"no fetch call for {message!r}"
    assert fetch_calls[0].arguments["url"] == url


def test_summarise_does_not_trigger_the_calculator():
    """"sum" inside "summarise" used to route to calculator_tool."""
    plan = HeuristicPlanner().plan(message="Summarise this page: https://example.com", user_id="u1")
    assert "calculator_tool" not in {c.name for c in plan.tool_calls}


def test_real_calculator_requests_still_route():
    plan = HeuristicPlanner().plan(message="calculate 450 + 120", user_id="u1")
    assert "calculator_tool" in {c.name for c in plan.tool_calls}


def test_messages_without_urls_do_not_call_out():
    plan = HeuristicPlanner().plan(message="What is your cancellation policy?", user_id="u1")
    assert "fetch" not in {c.name for c in plan.tool_calls}
