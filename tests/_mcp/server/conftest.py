# Copyright 2026 Marimo. All rights reserved.
"""Shared fixtures and helpers for MCP server tests."""

from __future__ import annotations

from typing import Any, Optional
from unittest.mock import MagicMock

import pytest

pytest.importorskip("mcp", reason="MCP requires Python 3.10+")

from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.authentication import AuthenticationMiddleware

from marimo._ai._tools.base import ToolContext
from marimo._ast.cell import CellConfig
from marimo._ast.models import CellData
from marimo._mcp.server.main import setup_mcp_server
from marimo._messaging.cell_output import CellChannel, CellOutput
from marimo._messaging.notification import CellNotification, VariableValue
from marimo._server.api.middleware import AuthBackend
from marimo._session.model import ConnectionState
from marimo._session.state.session_view import SessionView
from marimo._types.ids import CellId_t, SessionId
from tests._server.mocks import get_mock_session_manager


def make_cell_notification(
    cell_id: CellId_t,
    *,
    output: Optional[CellOutput] = None,
    console: Optional[CellOutput | list[CellOutput]] = None,
    status: Optional[str] = None,
) -> CellNotification:
    """Create a CellNotification with the given fields."""
    return CellNotification(
        cell_id=cell_id,
        output=output,
        console=console,
        status=status,
    )


def make_error_output(errors: list[dict[str, Any]]) -> CellOutput:
    """Create a CellOutput with MARIMO_ERROR channel and error data."""
    return CellOutput(
        channel=CellChannel.MARIMO_ERROR,
        mimetype="application/vnd.marimo+error",
        data=errors,
    )


def make_tool_context_with_session(
    *,
    session_id: SessionId = "test-session",
    cells: Optional[dict[CellId_t, str]] = None,
    cell_notifications: Optional[dict[CellId_t, CellNotification]] = None,
    variable_values: Optional[dict[str, VariableValue]] = None,
    execution_times: Optional[dict[CellId_t, float]] = None,
    notebook_filename: str = "test_notebook.py",
    connection_state: ConnectionState = ConnectionState.OPEN,
) -> ToolContext:
    """Create a ToolContext backed by a mock Starlette app with session state.

    This is the primary API for test authors. It builds a realistic
    mock session with the given state and returns a ToolContext that
    tools can use.
    """
    cells = cells or {}
    cell_notifications = cell_notifications or {}
    variable_values = variable_values or {}
    execution_times = execution_times or {}

    # Build CellData objects
    cell_data_list: list[CellData] = []
    for cell_id, code in cells.items():
        cell_data_list.append(
            CellData(
                cell_id=cell_id,
                code=code,
                name="__",
                config=CellConfig(),
                cell=None,
            )
        )

    # Build a mock cell_manager
    cell_manager = MagicMock()
    cell_manager.cell_data.return_value = cell_data_list

    def get_cell_data(cid: CellId_t) -> Optional[CellData]:
        for cd in cell_data_list:
            if cd.cell_id == cid:
                return cd
        return None

    cell_manager.get_cell_data.side_effect = get_cell_data

    # Build a real SessionView with state set directly
    session_view = SessionView()
    session_view.cell_notifications = dict(cell_notifications)
    session_view.variable_values = dict(variable_values)
    session_view.last_execution_time = dict(execution_times)

    # Build mock app_file_manager
    app_file_manager = MagicMock()
    app_file_manager.filename = notebook_filename
    app_file_manager.path = f"/path/to/{notebook_filename}"
    app_file_manager.app.cell_manager = cell_manager

    # Build mock session
    session = MagicMock()
    session.session_view = session_view
    session.app_file_manager = app_file_manager
    session.connection_state.return_value = connection_state

    # Build mock SessionManager
    session_manager = MagicMock()
    session_manager.sessions = {session_id: session}
    session_manager.get_session.side_effect = lambda sid: (
        session_manager.sessions.get(sid)
    )
    session_manager.get_active_connection_count.return_value = len(
        session_manager.sessions
    )

    # Build Starlette app
    app = Starlette()
    app.state.session_manager = session_manager

    return ToolContext(app=app)


@pytest.fixture
def create_mcp_test_app():
    """Factory fixture that creates a Starlette app with MCP server mounted.

    Accepts an optional custom session_manager.
    Used by protocol-level tests and can replace the local helper
    in test_mcp_server.py.
    """

    def _create(session_manager=None):
        app = Starlette(
            middleware=[
                Middleware(
                    AuthenticationMiddleware,
                    backend=AuthBackend(should_authenticate=False),
                ),
            ],
        )
        app.state.session_manager = (
            session_manager or get_mock_session_manager()
        )
        setup_mcp_server(app)
        return app

    return _create
