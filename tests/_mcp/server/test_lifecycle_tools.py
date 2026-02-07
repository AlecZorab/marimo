# Copyright 2026 Marimo. All rights reserved.
"""Tests for notebook lifecycle MCP tools (open_notebook, close_notebook)."""

from __future__ import annotations

import pytest

pytest.importorskip("mcp", reason="MCP requires Python 3.10+")

from unittest.mock import MagicMock

from marimo._ai._tools.tools.lifecycle import (
    CloseNotebook,
    CloseNotebookArgs,
    OpenNotebook,
    OpenNotebookArgs,
)
from marimo._ai._tools.utils.exceptions import ToolExecutionError
from marimo._session.model import ConnectionState
from marimo._types.ids import SessionId
from tests._mcp.server.conftest import make_tool_context_with_session

SESSION_ID: SessionId = SessionId("test-session")
SESSION_ID_2: SessionId = SessionId("test-session-2")


# ---------------------------------------------------------------------------
# TestOpenNotebook
# ---------------------------------------------------------------------------
class TestOpenNotebook:
    """OpenNotebook finds running sessions by file path."""

    @pytest.mark.asyncio
    async def test_finds_existing_session(self):
        ctx = make_tool_context_with_session(
            session_id=SESSION_ID,
            notebook_filename="my_notebook.py",
        )
        tool = OpenNotebook(ctx)
        fn = tool.as_mcp_tool_fn()
        result = await fn(
            OpenNotebookArgs(file_path="/path/to/my_notebook.py")
        )
        assert isinstance(result, dict)
        assert result["status"] == "success"
        assert result["notebook"]["session_id"] == SESSION_ID
        assert result["notebook"]["name"] == "my_notebook.py"

    @pytest.mark.asyncio
    async def test_no_session_for_file(self):
        ctx = make_tool_context_with_session(
            session_id=SESSION_ID,
            notebook_filename="other_notebook.py",
        )
        tool = OpenNotebook(ctx)
        fn = tool.as_mcp_tool_fn()
        with pytest.raises(ToolExecutionError, match="No running session"):
            await fn(OpenNotebookArgs(file_path="/path/to/nonexistent.py"))

    @pytest.mark.asyncio
    async def test_skips_closed_sessions(self):
        ctx = make_tool_context_with_session(
            session_id=SESSION_ID,
            notebook_filename="my_notebook.py",
            connection_state=ConnectionState.CLOSED,
        )
        tool = OpenNotebook(ctx)
        fn = tool.as_mcp_tool_fn()
        with pytest.raises(ToolExecutionError, match="No running session"):
            await fn(OpenNotebookArgs(file_path="/path/to/my_notebook.py"))

    @pytest.mark.asyncio
    async def test_finds_orphaned_session(self):
        ctx = make_tool_context_with_session(
            session_id=SESSION_ID,
            notebook_filename="my_notebook.py",
            connection_state=ConnectionState.ORPHANED,
        )
        tool = OpenNotebook(ctx)
        fn = tool.as_mcp_tool_fn()
        result = await fn(
            OpenNotebookArgs(file_path="/path/to/my_notebook.py")
        )
        assert isinstance(result, dict)
        assert result["status"] == "success"
        assert result["notebook"]["session_id"] == SESSION_ID

    @pytest.mark.asyncio
    async def test_dict_args_coercion(self):
        ctx = make_tool_context_with_session(
            session_id=SESSION_ID,
            notebook_filename="my_notebook.py",
        )
        tool = OpenNotebook(ctx)
        fn = tool.as_mcp_tool_fn()
        result = await fn(
            {"file_path": "/path/to/my_notebook.py"}  # type: ignore[arg-type]
        )
        assert isinstance(result, dict)
        assert result["status"] == "success"

    @pytest.mark.asyncio
    async def test_returns_next_steps(self):
        ctx = make_tool_context_with_session(
            session_id=SESSION_ID,
            notebook_filename="my_notebook.py",
        )
        tool = OpenNotebook(ctx)
        fn = tool.as_mcp_tool_fn()
        result = await fn(
            OpenNotebookArgs(file_path="/path/to/my_notebook.py")
        )
        assert isinstance(result, dict)
        assert result["next_steps"] is not None
        assert len(result["next_steps"]) > 0

    @pytest.mark.asyncio
    async def test_empty_sessions(self):
        ctx = make_tool_context_with_session(session_id=SESSION_ID)
        ctx.session_manager.sessions = {}
        tool = OpenNotebook(ctx)
        fn = tool.as_mcp_tool_fn()
        with pytest.raises(ToolExecutionError, match="No running session"):
            await fn(OpenNotebookArgs(file_path="/some/path.py"))


# ---------------------------------------------------------------------------
# TestCloseNotebook
# ---------------------------------------------------------------------------
class TestCloseNotebook:
    """CloseNotebook shuts down a session by session ID."""

    @pytest.mark.asyncio
    async def test_closes_session(self):
        ctx = make_tool_context_with_session(
            session_id=SESSION_ID,
            notebook_filename="my_notebook.py",
        )
        ctx.session_manager.close_session.return_value = True
        # After closing, sessions dict should be empty
        ctx.session_manager.close_session.side_effect = lambda sid: (
            ctx.session_manager.sessions.pop(sid, None) is not None
        )

        tool = CloseNotebook(ctx)
        fn = tool.as_mcp_tool_fn()
        result = await fn(CloseNotebookArgs(session_id=SESSION_ID))
        assert isinstance(result, dict)
        assert result["status"] == "success"
        assert "closed successfully" in result["message"]
        assert result["remaining_notebooks"] == []

    @pytest.mark.asyncio
    async def test_session_not_found(self):
        ctx = make_tool_context_with_session(session_id=SESSION_ID)
        # Override get_session to return None for the target
        ctx.session_manager.get_session.side_effect = lambda sid: (
            None
            if sid == "nonexistent"
            else ctx.session_manager.sessions.get(sid)
        )
        tool = CloseNotebook(ctx)
        fn = tool.as_mcp_tool_fn()
        with pytest.raises(ToolExecutionError, match="not found"):
            await fn(CloseNotebookArgs(session_id="nonexistent"))

    @pytest.mark.asyncio
    async def test_close_returns_remaining(self):
        """After closing one session, remaining sessions are listed."""
        # Create a context with one session
        ctx = make_tool_context_with_session(
            session_id=SESSION_ID,
            notebook_filename="first.py",
        )

        # Add a second session
        second_session = MagicMock()
        second_session.connection_state.return_value = ConnectionState.OPEN
        second_session.app_file_manager.filename = "second.py"
        second_session.app_file_manager.path = "/path/to/second.py"
        ctx.session_manager.sessions[SESSION_ID_2] = second_session
        ctx.session_manager.get_session.side_effect = lambda sid: (
            ctx.session_manager.sessions.get(sid)
        )

        # When closing first session, remove it from sessions dict
        def close_side_effect(sid):
            return ctx.session_manager.sessions.pop(sid, None) is not None

        ctx.session_manager.close_session.side_effect = close_side_effect

        tool = CloseNotebook(ctx)
        fn = tool.as_mcp_tool_fn()
        result = await fn(CloseNotebookArgs(session_id=SESSION_ID))
        assert isinstance(result, dict)
        assert result["status"] == "success"
        remaining = result["remaining_notebooks"]
        assert len(remaining) == 1
        assert remaining[0]["session_id"] == SESSION_ID_2
        assert remaining[0]["name"] == "second.py"

    @pytest.mark.asyncio
    async def test_dict_args_coercion(self):
        ctx = make_tool_context_with_session(
            session_id=SESSION_ID,
            notebook_filename="my_notebook.py",
        )
        ctx.session_manager.close_session.return_value = True
        tool = CloseNotebook(ctx)
        fn = tool.as_mcp_tool_fn()
        result = await fn(
            {"session_id": SESSION_ID}  # type: ignore[arg-type]
        )
        assert isinstance(result, dict)
        assert result["status"] == "success"

    @pytest.mark.asyncio
    async def test_close_failure(self):
        """If close_session returns False, an error is raised."""
        ctx = make_tool_context_with_session(session_id=SESSION_ID)
        ctx.session_manager.close_session.return_value = False
        tool = CloseNotebook(ctx)
        fn = tool.as_mcp_tool_fn()
        with pytest.raises(ToolExecutionError, match="Failed to close"):
            await fn(CloseNotebookArgs(session_id=SESSION_ID))
