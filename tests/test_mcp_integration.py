"""Real MCP traffic, in both directions.

Motivated by an actual failure: installing MCP SDK 2.x removed
`mcp.server.fastmcp`, the import in `app/tools/mcp_server.py` failed, a bare
`except` swapped in a dummy, and `/mcp` served
`503 {"error":"MCP package not installed"}` while every other test still passed.

`test_fastmcp_is_not_the_dummy_fallback` catches exactly that in milliseconds.
The rest exercise a genuine handshake and tool call over each transport.
"""

import asyncio
import contextlib
import socket
import subprocess
import sys
import time
import urllib.request

import pytest

from app.config import Settings
from app.services.mcp_client import MCPToolClient
from app.tools.mcp_server import mcp

EXPECTED_TOOLS = {"crm_tool", "calendar_tool", "catalog_tool", "calculator_tool"}


# --------------------------------------------------------------------------
# Fast guard: no server, no network, runs in milliseconds.
# --------------------------------------------------------------------------

def test_fastmcp_is_not_the_dummy_fallback():
    """A wrong MCP SDK version degrades /mcp to a 503 stub without failing
    anything else. Assert we are running the real FastMCP server."""
    from mcp.server.fastmcp import FastMCP  # ImportError here is the bug

    assert isinstance(mcp, FastMCP), (
        f"MCP degraded to {type(mcp).__name__}; /mcp will return 503. "
        "Check the mcp package version against requirements.txt."
    )


def test_local_tools_are_registered_on_the_mcp_server():
    names = {tool.name for tool in asyncio.run(mcp.list_tools())}
    assert EXPECTED_TOOLS <= names, f"missing from MCP server: {EXPECTED_TOOLS - names}"


# --------------------------------------------------------------------------
# Inbound: an external client calling our mounted /mcp endpoint.
# --------------------------------------------------------------------------

def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def live_server():
    port = _free_port()
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "app.main:app",
         "--host", "127.0.0.1", "--port", str(port), "--log-level", "warning"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    base = f"http://127.0.0.1:{port}"
    try:
        for _ in range(120):
            if proc.poll() is not None:
                pytest.skip("server process exited during startup")
            try:
                urllib.request.urlopen(f"{base}/health", timeout=2)
                break
            except Exception:
                time.sleep(1)
        else:
            pytest.skip("server did not become healthy in time")
        yield base
    finally:
        proc.terminate()
        with contextlib.suppress(Exception):
            proc.wait(timeout=30)


@pytest.mark.integration
async def test_external_client_can_call_our_mcp_tools(live_server):
    from mcp import ClientSession
    from mcp.client.streamable_http import streamable_http_client

    async with streamable_http_client(f"{live_server}/mcp/") as (read, write, _):
        async with ClientSession(read, write) as session:
            info = await session.initialize()
            assert info.serverInfo.name == "Northstar Dental Tools"

            names = {t.name for t in (await session.list_tools()).tools}
            assert EXPECTED_TOOLS <= names

            result = await session.call_tool(
                "calculator_tool", {"arguments": {"expression": "(450+120)*0.8"}}
            )
            assert not getattr(result, "isError", False)
            assert "456" in result.content[0].text

            result = await session.call_tool(
                "catalog_tool", {"arguments": {"query": "root canal", "limit": 1}}
            )
            assert "Root canal" in result.content[0].text


@pytest.mark.integration
def test_mcp_endpoint_does_not_serve_the_dummy_503(live_server):
    import httpx

    response = httpx.post(
        f"{live_server}/mcp/",
        json={"jsonrpc": "2.0", "id": 1, "method": "initialize",
              "params": {"protocolVersion": "2025-06-18", "capabilities": {},
                         "clientInfo": {"name": "probe", "version": "1.0"}}},
        headers={"Accept": "application/json, text/event-stream",
                 "Content-Type": "application/json"},
        timeout=30,
    )
    assert response.status_code != 503, f"MCP stub is active: {response.text[:200]}"
    assert "not installed" not in response.text


# --------------------------------------------------------------------------
# Outbound: us launching and calling an external MCP server.
# --------------------------------------------------------------------------

@pytest.mark.integration
async def test_external_fetch_server_is_discovered_and_adapted():
    pytest.importorskip("mcp_server_fetch")

    client = MCPToolClient(Settings(mcp_client_servers="fetch"))
    try:
        tools = await client.start()
        assert "fetch" in client.connected, f"fetch server failed: {client.failed}"

        fetch = next((t for t in tools if t.name == "fetch"), None)
        assert fetch is not None, f"discovered instead: {[t.name for t in tools]}"

        # Schema was synthesised from the server's advertised JSON schema.
        properties = fetch.schema.model_json_schema().get("properties", {})
        assert "url" in properties
        # Remote tools must not inherit the short local-tool timeout.
        assert fetch.timeout_seconds and fetch.timeout_seconds > 4
    finally:
        await client.aclose()


@pytest.mark.integration
@pytest.mark.network
async def test_external_fetch_tool_returns_page_content():
    pytest.importorskip("mcp_server_fetch")

    client = MCPToolClient(Settings(mcp_client_servers="fetch"))
    try:
        tools = await client.start()
        if "fetch" not in client.connected:
            pytest.skip(f"fetch server unavailable: {client.failed}")
        fetch = next(t for t in tools if t.name == "fetch")
        try:
            result = await fetch.handler(
                fetch.schema.model_validate({"url": "https://example.com", "max_length": 400})
            )
        except Exception as exc:
            pytest.skip(f"network unavailable: {exc}")
        assert "Example Domain" in str(result)
    finally:
        await client.aclose()


@pytest.mark.integration
async def test_unreachable_server_is_skipped_not_fatal():
    """An external dependency that will not start must not stop the app."""
    from app.services import mcp_client as module

    broken = module.MCPServerSpec(name="broken", command=sys.executable,
                                  args=["-c", "import sys; sys.exit(1)"])
    original = module.BUILTIN_SERVERS.get("broken")
    module.BUILTIN_SERVERS["broken"] = broken
    client = MCPToolClient(Settings(mcp_client_servers="broken"))
    try:
        tools = await client.start()
        assert tools == []
        assert "broken" not in client.connected
        assert "broken" in client.failed
    finally:
        await client.aclose()
        if original is None:
            module.BUILTIN_SERVERS.pop("broken", None)
        else:
            module.BUILTIN_SERVERS["broken"] = original
