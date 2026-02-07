# Copyright 2026 Marimo. All rights reserved.
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Optional

from marimo._ai._tools.base import ToolBase
from marimo._ai._tools.types import (
    MarimoNotebookInfo,
    SuccessResult,
    ToolGuidelines,
)
from marimo._ai._tools.utils.exceptions import ToolExecutionError
from marimo._session.model import ConnectionState
from marimo._types.ids import SessionId


@dataclass
class OpenNotebookArgs:
    file_path: str


@dataclass
class OpenNotebookOutput(SuccessResult):
    notebook: Optional[MarimoNotebookInfo] = None


class OpenNotebook(ToolBase[OpenNotebookArgs, OpenNotebookOutput]):
    """Find a running marimo session for a given notebook file path.

    If a session is already open for the file, returns its session ID and info.
    If no session exists, returns an error with instructions to open the
    notebook in a browser first.

    Returns:
        Session info for the notebook if it is currently running.
    """

    guidelines = ToolGuidelines(
        when_to_use=[
            "To get the session ID for a notebook you know the file path of",
            "Before performing operations on a specific notebook file",
        ],
        avoid_if=[
            "You already have the session ID from get_active_notebooks",
        ],
        prerequisites=[
            "The notebook must already be open in the browser to have a session",
        ],
    )

    def handle(self, args: OpenNotebookArgs) -> OpenNotebookOutput:
        context = self.context
        session_manager = context.session_manager
        file_path = os.path.abspath(args.file_path)

        # Search through active sessions for one matching this file path
        for session_id, session in session_manager.sessions.items():
            state = session.connection_state()
            if state not in (ConnectionState.OPEN, ConnectionState.ORPHANED):
                continue

            session_path = session.app_file_manager.path
            if session_path and os.path.abspath(session_path) == file_path:
                filename = session.app_file_manager.filename
                basename = (
                    os.path.basename(filename) if filename else "notebook"
                )
                notebook_info = MarimoNotebookInfo(
                    name=basename,
                    path=file_path,
                    session_id=session_id,
                )
                return OpenNotebookOutput(
                    notebook=notebook_info,
                    message=f"Found running session for {basename}",
                    next_steps=[
                        "Use get_lightweight_cell_map to see the notebook contents",
                        "Use get_notebook_errors to check for errors",
                    ],
                )

        raise ToolExecutionError(
            f"No running session found for {file_path}",
            code="NO_SESSION_FOR_FILE",
            is_retryable=False,
            suggested_fix=(
                "Open the notebook in the browser first, then retry. "
                "Use get_active_notebooks to see currently running sessions."
            ),
            meta={"file_path": file_path},
        )


@dataclass
class CloseNotebookArgs:
    session_id: str


@dataclass
class RemainingNotebook(MarimoNotebookInfo):
    pass


@dataclass
class CloseNotebookOutput(SuccessResult):
    remaining_notebooks: list[RemainingNotebook] = field(default_factory=list)


class CloseNotebook(ToolBase[CloseNotebookArgs, CloseNotebookOutput]):
    """Shut down a running marimo notebook session.

    Closes the session's kernel and cleans up resources. The notebook file
    is not deleted.

    Returns:
        A list of remaining active notebook sessions after closing.
    """

    guidelines = ToolGuidelines(
        when_to_use=[
            "When you need to shut down a specific notebook session",
            "To free resources from a notebook that is no longer needed",
        ],
        avoid_if=[
            "The notebook has unsaved work you want to keep",
        ],
        prerequisites=[
            "You need a valid session_id from get_active_notebooks or open_notebook",
        ],
        side_effects=[
            "The notebook kernel will be stopped",
            "Any unsaved state in the kernel will be lost",
            "Connected browser tabs will be disconnected",
        ],
    )

    def handle(self, args: CloseNotebookArgs) -> CloseNotebookOutput:
        context = self.context
        session_manager = context.session_manager
        session_id = SessionId(args.session_id)

        # Verify the session exists before closing
        session = session_manager.get_session(session_id)
        if session is None:
            raise ToolExecutionError(
                f"Session {args.session_id} not found",
                code="SESSION_NOT_FOUND",
                is_retryable=False,
                suggested_fix="Use get_active_notebooks to find valid session IDs.",
                meta={"session_id": args.session_id},
            )

        closed = session_manager.close_session(session_id)
        if not closed:
            raise ToolExecutionError(
                f"Failed to close session {args.session_id}",
                code="CLOSE_FAILED",
                is_retryable=True,
                suggested_fix="The session may have already been closed. Use get_active_notebooks to check.",
                meta={"session_id": args.session_id},
            )

        # Collect remaining active sessions
        remaining: list[RemainingNotebook] = []
        for sid, sess in session_manager.sessions.items():
            state = sess.connection_state()
            if state in (ConnectionState.OPEN, ConnectionState.ORPHANED):
                filename = sess.app_file_manager.filename
                basename = (
                    os.path.basename(filename) if filename else "new notebook"
                )
                full_path = sess.app_file_manager.path
                remaining.append(
                    RemainingNotebook(
                        name=basename,
                        path=full_path or "(unsaved)",
                        session_id=sid,
                    )
                )

        return CloseNotebookOutput(
            remaining_notebooks=remaining,
            message=f"Session {args.session_id} closed successfully",
            next_steps=[
                "Use get_active_notebooks to see remaining sessions",
            ],
        )
