# Copyright 2026 Marimo. All rights reserved.
"""Protocol-level smoke tests for MCP server wiring."""

from __future__ import annotations

import pytest

pytest.importorskip("mcp", reason="MCP requires Python 3.10+")

from starlette.testclient import TestClient

from marimo._ai._tools.tools_registry import SUPPORTED_BACKEND_AND_MCP_TOOLS
from marimo._mcp.server._prompts.registry import SUPPORTED_MCP_PROMPTS
from marimo._mcp.server.lifespan import mcp_server_lifespan
from marimo._utils.case import to_snake_case


class TestToolRegistration:
    """Verify all tools are registered on the FastMCP instance."""

    def test_all_tools_registered(self, create_mcp_test_app):
        app = create_mcp_test_app()
        mcp = app.state.mcp

        # NOTE: Accesses private FastMCP internals — may need updating
        # if the MCP SDK changes its internal structure.
        registered_tools = mcp._tool_manager._tools
        registered_names = set(registered_tools.keys())

        # Expected names from the registry
        expected_names = set()
        for tool_cls in SUPPORTED_BACKEND_AND_MCP_TOOLS:
            name = (
                tool_cls.name
                if tool_cls.name
                else to_snake_case(tool_cls.__name__)
            )
            expected_names.add(name)

        assert expected_names.issubset(registered_names), (
            f"Missing tools: {expected_names - registered_names}"
        )

    def test_correct_tool_count(self, create_mcp_test_app):
        app = create_mcp_test_app()
        mcp = app.state.mcp
        registered_tools = mcp._tool_manager._tools
        assert len(registered_tools) == len(SUPPORTED_BACKEND_AND_MCP_TOOLS)


class TestPromptRegistration:
    """Verify all prompts are registered on the FastMCP instance."""

    def test_all_prompts_registered(self, create_mcp_test_app):
        app = create_mcp_test_app()
        mcp = app.state.mcp

        registered_prompts = mcp._prompt_manager._prompts
        assert len(registered_prompts) == len(SUPPORTED_MCP_PROMPTS)


class TestJSONRPCEndpoint:
    """Verify the JSON-RPC HTTP endpoint accepts requests."""

    def test_mcp_route_exists(self, create_mcp_test_app):
        app = create_mcp_test_app()
        assert any("/mcp" in str(route.path) for route in app.routes)

    @pytest.mark.asyncio
    async def test_endpoint_responds(self, create_mcp_test_app):
        """POST to /mcp/server should not return 403/404/500."""
        app = create_mcp_test_app()
        async with mcp_server_lifespan(app):
            client = TestClient(app)
            # Send a minimal JSON-RPC initialize request
            response = client.post(
                "/mcp/server",
                json={
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {
                        "protocolVersion": "2025-03-26",
                        "capabilities": {},
                        "clientInfo": {
                            "name": "test-client",
                            "version": "0.1.0",
                        },
                    },
                },
                headers={
                    "Content-Type": "application/json",
                    "Accept": "application/json, text/event-stream",
                },
            )
            # The endpoint should respond (not 403/404/500)
            assert response.status_code not in (403, 404, 500), (
                f"Unexpected status {response.status_code}: {response.text}"
            )
