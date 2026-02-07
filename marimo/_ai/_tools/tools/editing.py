# Copyright 2026 Marimo. All rights reserved.
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from marimo._ai._tools.base import ToolBase
from marimo._ai._tools.types import SuccessResult, ToolGuidelines
from marimo._ai._tools.utils.exceptions import ToolExecutionError
from marimo._runtime.commands import (
    ExecuteCellsCommand,
    ExecuteStaleCellsCommand,
    SyncGraphCommand,
)
from marimo._types.ids import CellId_t, SessionId


# ---------------------------------------------------------------------------
# EditCell
# ---------------------------------------------------------------------------
@dataclass
class EditCellArgs:
    session_id: SessionId
    cell_id: CellId_t
    code: str


@dataclass
class EditCellOutput(SuccessResult):
    cell_id: str = ""


class EditCell(ToolBase[EditCellArgs, EditCellOutput]):
    """Update a cell's code without triggering execution.

    This tool atomically updates the code of a single cell in the notebook
    graph. The cell becomes stale but is not executed. Use run_cells
    afterwards to execute it.

    Args:
        session_id: The session ID of the notebook from get_active_notebooks
        cell_id: The cell ID to update from get_lightweight_cell_map
        code: The new Python code for the cell
    """

    guidelines = ToolGuidelines(
        when_to_use=[
            "When you need to change a cell's code without running it",
            "When preparing multiple cell edits before a batch execution",
        ],
        prerequisites=[
            "You must have a valid session id from an active notebook",
            "You must have a valid cell id from get_lightweight_cell_map",
        ],
        side_effects=[
            "The cell's code is updated in the kernel graph",
            "The cell becomes stale and will need to be run",
        ],
    )

    def handle(self, args: EditCellArgs) -> EditCellOutput:
        session = self.context.get_session(args.session_id)
        cell_manager = session.app_file_manager.app.cell_manager

        # Validate the cell exists
        cell_data = cell_manager.get_cell_data(args.cell_id)
        if cell_data is None:
            raise ToolExecutionError(
                f"Cell {args.cell_id} not found in session {args.session_id}",
                code="CELL_NOT_FOUND",
                is_retryable=False,
                suggested_fix="Use get_lightweight_cell_map to find valid cell IDs",
            )

        # Build the full cell map with the updated code for this cell
        cells: dict[CellId_t, str] = {}
        for cd in cell_manager.cell_data():
            if cd.cell_id == args.cell_id:
                cells[cd.cell_id] = args.code
            else:
                cells[cd.cell_id] = cd.code

        # Sync graph with run_ids=[] to update code without executing
        session.put_control_request(
            SyncGraphCommand(
                cells=cells,
                run_ids=[],
                delete_ids=[],
            ),
            from_consumer_id=None,
        )

        return EditCellOutput(
            cell_id=args.cell_id,
            message=f"Cell {args.cell_id} code updated. Use run_cells to execute.",
            next_steps=[
                "Use run_cells to execute this cell and its dependents",
                "Use get_cell_runtime_data to inspect the cell state",
            ],
        )


# ---------------------------------------------------------------------------
# RunCells
# ---------------------------------------------------------------------------
@dataclass
class RunCellsArgs:
    session_id: SessionId
    cell_ids: Optional[list[CellId_t]] = None


@dataclass
class RunCellsOutput(SuccessResult):
    ran_cell_ids: list[str] = field(default_factory=list)


class RunCells(ToolBase[RunCellsArgs, RunCellsOutput]):
    """Execute specified cells, or all stale cells if no cell_ids provided.

    When cell_ids are provided, those specific cells are executed with their
    current code. When no cell_ids are provided, all stale cells in the
    notebook are executed.

    Args:
        session_id: The session ID of the notebook from get_active_notebooks
        cell_ids: Optional list of cell IDs to execute. If omitted, runs all stale cells.
    """

    guidelines = ToolGuidelines(
        when_to_use=[
            "After editing cells with edit_cell to execute the changes",
            "To re-run specific cells or bring the notebook up to date",
        ],
        prerequisites=[
            "You must have a valid session id from an active notebook",
            "Cell IDs (if provided) must be valid from get_lightweight_cell_map",
        ],
        side_effects=[
            "Cells are executed and their outputs are updated",
            "Dependent cells may also be re-executed reactively",
        ],
    )

    def handle(self, args: RunCellsArgs) -> RunCellsOutput:
        session = self.context.get_session(args.session_id)

        if args.cell_ids is None or len(args.cell_ids) == 0:
            # Run all stale cells
            session.put_control_request(
                ExecuteStaleCellsCommand(),
                from_consumer_id=None,
            )
            return RunCellsOutput(
                ran_cell_ids=[],
                message="Triggered execution of all stale cells.",
                next_steps=[
                    "Use get_cell_runtime_data to check execution results",
                    "Use get_notebook_errors to check for any errors",
                ],
            )

        # Validate all cell IDs exist and collect their codes
        cell_manager = session.app_file_manager.app.cell_manager
        cell_ids: list[CellId_t] = []
        codes: list[str] = []
        for cell_id in args.cell_ids:
            cell_data = cell_manager.get_cell_data(cell_id)
            if cell_data is None:
                raise ToolExecutionError(
                    f"Cell {cell_id} not found in session {args.session_id}",
                    code="CELL_NOT_FOUND",
                    is_retryable=False,
                    suggested_fix="Use get_lightweight_cell_map to find valid cell IDs",
                )
            cell_ids.append(cell_id)
            codes.append(cell_data.code)

        session.put_control_request(
            ExecuteCellsCommand(
                cell_ids=cell_ids,
                codes=codes,
            ),
            from_consumer_id=None,
        )

        return RunCellsOutput(
            ran_cell_ids=list(cell_ids),
            message=f"Triggered execution of {len(cell_ids)} cell(s).",
            next_steps=[
                "Use get_cell_runtime_data to check execution results",
                "Use get_notebook_errors to check for any errors",
            ],
        )
