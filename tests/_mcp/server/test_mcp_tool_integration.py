# Copyright 2026 Marimo. All rights reserved.
"""Integration tests for MCP tools via as_mcp_tool_fn()."""

from __future__ import annotations

from dataclasses import is_dataclass

import pytest

pytest.importorskip("mcp", reason="MCP requires Python 3.10+")

from marimo._ai._tools.tools.cells import (
    GetBatchCellOutputs,
    GetBatchCellOutputsArgs,
    GetCellOutputArgs,
    GetCellOutputs,
    GetCellRuntimeData,
    GetCellRuntimeDataArgs,
    GetLightweightCellMap,
    GetLightweightCellMapArgs,
)
from marimo._ai._tools.tools.datasource import (
    GetDatabaseTables,
    GetDatabaseTablesArgs,
)
from marimo._ai._tools.tools.errors import (
    GetNotebookErrors,
    GetNotebookErrorsArgs,
)
from marimo._ai._tools.tools.notebooks import GetActiveNotebooks
from marimo._ai._tools.tools.rules import GetMarimoRules
from marimo._ai._tools.tools.tables_and_variables import (
    GetTablesAndVariables,
    TablesAndVariablesArgs,
)
from marimo._ai._tools.tools_registry import SUPPORTED_BACKEND_AND_MCP_TOOLS
from marimo._ai._tools.types import EmptyArgs
from marimo._ai._tools.utils.exceptions import ToolExecutionError
from marimo._messaging.cell_output import CellChannel, CellOutput
from marimo._messaging.notification import VariableValue
from marimo._types.ids import CellId_t
from tests._mcp.server.conftest import (
    make_cell_notification,
    make_error_output,
    make_tool_context_with_session,
)

SESSION_ID = "test-session"
CELL_1: CellId_t = "cell-001"
CELL_2: CellId_t = "cell-002"


# ---------------------------------------------------------------------------
# TestGetMarimoRules
# ---------------------------------------------------------------------------
class TestGetMarimoRules:
    """GetMarimoRules returns rules content without needing a session."""

    @pytest.mark.asyncio
    async def test_returns_rules_content(self):
        ctx = make_tool_context_with_session()
        tool = GetMarimoRules(ctx)
        fn = tool.as_mcp_tool_fn()
        result = await fn(EmptyArgs())
        assert isinstance(result, dict)
        assert result["status"] == "success"
        # Either bundled or fetched — content should be present
        assert "rules_content" in result

    @pytest.mark.asyncio
    async def test_dict_args_coercion(self):
        ctx = make_tool_context_with_session()
        tool = GetMarimoRules(ctx)
        fn = tool.as_mcp_tool_fn()
        # MCP SDK sends dicts, not dataclasses
        result = await fn({})  # type: ignore[arg-type]
        assert isinstance(result, dict)
        assert result["status"] == "success"


# ---------------------------------------------------------------------------
# TestGetActiveNotebooks
# ---------------------------------------------------------------------------
class TestGetActiveNotebooks:
    """GetActiveNotebooks lists sessions and returns summary."""

    @pytest.mark.asyncio
    async def test_lists_sessions(self):
        ctx = make_tool_context_with_session(
            session_id=SESSION_ID,
            notebook_filename="my_notebook.py",
        )
        tool = GetActiveNotebooks(ctx)
        fn = tool.as_mcp_tool_fn()
        result = await fn(EmptyArgs())
        assert isinstance(result, dict)
        assert result["status"] == "success"
        data = result["data"]
        assert data["summary"]["total_notebooks"] == 1
        assert len(data["notebooks"]) == 1
        nb = data["notebooks"][0]
        assert nb["name"] == "my_notebook.py"
        assert nb["session_id"] == SESSION_ID

    @pytest.mark.asyncio
    async def test_empty_sessions(self):
        ctx = make_tool_context_with_session(session_id=SESSION_ID)
        # Remove all sessions to simulate no active notebooks
        ctx.session_manager.sessions = {}
        tool = GetActiveNotebooks(ctx)
        fn = tool.as_mcp_tool_fn()
        result = await fn(EmptyArgs())
        assert isinstance(result, dict)
        data = result["data"]
        assert data["summary"]["total_notebooks"] == 0
        assert data["notebooks"] == []


# ---------------------------------------------------------------------------
# TestGetLightweightCellMap
# ---------------------------------------------------------------------------
class TestGetLightweightCellMap:
    """GetLightweightCellMap returns cell previews."""

    @pytest.mark.asyncio
    async def test_cell_previews(self):
        ctx = make_tool_context_with_session(
            cells={
                CELL_1: "import marimo as mo\nprint('hello')\nx = 1",
                CELL_2: "y = x + 1",
            },
        )
        tool = GetLightweightCellMap(ctx)
        fn = tool.as_mcp_tool_fn()
        result = await fn(GetLightweightCellMapArgs(session_id=SESSION_ID))
        assert isinstance(result, dict)
        assert result["status"] == "success"
        assert result["total_cells"] == 2
        cells = result["cells"]
        assert len(cells) == 2
        # Default preview_lines=3 should include all 3 lines of cell 1
        assert "import marimo as mo" in cells[0]["preview"]
        assert cells[0]["cell_id"] == CELL_1

    @pytest.mark.asyncio
    async def test_preview_lines(self):
        ctx = make_tool_context_with_session(
            cells={
                CELL_1: "line1\nline2\nline3\nline4\nline5",
            },
        )
        tool = GetLightweightCellMap(ctx)
        fn = tool.as_mcp_tool_fn()
        result = await fn(
            GetLightweightCellMapArgs(session_id=SESSION_ID, preview_lines=2)
        )
        assert isinstance(result, dict)
        preview = result["cells"][0]["preview"]
        assert preview == "line1\nline2"

    @pytest.mark.asyncio
    async def test_dict_args_coercion(self):
        ctx = make_tool_context_with_session(
            cells={CELL_1: "x = 1"},
        )
        tool = GetLightweightCellMap(ctx)
        fn = tool.as_mcp_tool_fn()
        result = await fn({"session_id": SESSION_ID, "preview_lines": 1})  # type: ignore[arg-type]
        assert isinstance(result, dict)
        assert result["total_cells"] == 1

    @pytest.mark.asyncio
    async def test_runtime_state_fields(self):
        """Cell map includes runtime_state, has_output, has_console_output."""
        visual = CellOutput(
            channel=CellChannel.OUTPUT,
            mimetype="text/html",
            data="<h1>Hi</h1>",
        )
        console = [CellOutput.stdout("hello")]
        ctx = make_tool_context_with_session(
            cells={
                CELL_1: "x = 1",
                CELL_2: "y = 2",
            },
            cell_notifications={
                CELL_1: make_cell_notification(
                    CELL_1,
                    status="idle",
                    output=visual,
                    console=console,
                ),
                CELL_2: make_cell_notification(
                    CELL_2,
                    status="running",
                ),
            },
        )
        tool = GetLightweightCellMap(ctx)
        fn = tool.as_mcp_tool_fn()
        result = await fn(GetLightweightCellMapArgs(session_id=SESSION_ID))
        cells = result["cells"]

        # Cell 1: idle, has output & console
        assert cells[0]["runtime_state"] == "idle"
        assert cells[0]["has_output"] is True
        assert cells[0]["has_console_output"] is True

        # Cell 2: running, no output or console
        assert cells[1]["runtime_state"] == "running"
        assert cells[1]["has_output"] is False
        assert cells[1]["has_console_output"] is False

    @pytest.mark.asyncio
    async def test_runtime_state_no_notification(self):
        """Cells without notifications have None state and False flags."""
        ctx = make_tool_context_with_session(
            cells={CELL_1: "x = 1"},
        )
        tool = GetLightweightCellMap(ctx)
        fn = tool.as_mcp_tool_fn()
        result = await fn(GetLightweightCellMapArgs(session_id=SESSION_ID))
        cell = result["cells"][0]
        assert cell["runtime_state"] is None
        assert cell["has_output"] is False
        assert cell["has_console_output"] is False

    @pytest.mark.asyncio
    async def test_invalid_session(self):
        ctx = make_tool_context_with_session()
        tool = GetLightweightCellMap(ctx)
        fn = tool.as_mcp_tool_fn()
        with pytest.raises(ToolExecutionError, match="not found"):
            await fn(GetLightweightCellMapArgs(session_id="nonexistent"))


# ---------------------------------------------------------------------------
# TestGetCellRuntimeData
# ---------------------------------------------------------------------------
class TestGetCellRuntimeData:
    """GetCellRuntimeData returns code + metadata for a cell."""

    @pytest.mark.asyncio
    async def test_code_and_metadata(self):
        ctx = make_tool_context_with_session(
            cells={CELL_1: "x = 42"},
            cell_notifications={
                CELL_1: make_cell_notification(CELL_1, status="idle"),
            },
            execution_times={CELL_1: 123.0},
        )
        tool = GetCellRuntimeData(ctx)
        fn = tool.as_mcp_tool_fn()
        result = await fn(
            GetCellRuntimeDataArgs(session_id=SESSION_ID, cell_id=CELL_1)
        )
        assert isinstance(result, dict)
        assert result["status"] == "success"
        data = result["data"]
        assert data["code"] == "x = 42"
        assert data["session_id"] == SESSION_ID
        assert data["cell_id"] == CELL_1
        assert data["metadata"]["runtime_state"] == "idle"
        assert data["metadata"]["execution_time"] == 123.0

    @pytest.mark.asyncio
    async def test_cell_errors(self):
        error_output = make_error_output(
            [{"type": "NameError", "msg": "name 'z' is not defined"}]
        )
        ctx = make_tool_context_with_session(
            cells={CELL_1: "print(z)"},
            cell_notifications={
                CELL_1: make_cell_notification(CELL_1, output=error_output),
            },
        )
        tool = GetCellRuntimeData(ctx)
        fn = tool.as_mcp_tool_fn()
        result = await fn(
            GetCellRuntimeDataArgs(session_id=SESSION_ID, cell_id=CELL_1)
        )
        assert isinstance(result, dict)
        errors = result["data"]["errors"]
        assert len(errors) == 1
        assert errors[0]["type"] == "NameError"

    @pytest.mark.asyncio
    async def test_invalid_cell(self):
        ctx = make_tool_context_with_session(cells={CELL_1: "x = 1"})
        tool = GetCellRuntimeData(ctx)
        fn = tool.as_mcp_tool_fn()
        with pytest.raises(ToolExecutionError, match="not found"):
            await fn(
                GetCellRuntimeDataArgs(
                    session_id=SESSION_ID, cell_id="nonexistent"
                )
            )

    @pytest.mark.asyncio
    async def test_dict_args_coercion(self):
        ctx = make_tool_context_with_session(
            cells={CELL_1: "x = 1"},
            cell_notifications={
                CELL_1: make_cell_notification(CELL_1, status="idle"),
            },
        )
        tool = GetCellRuntimeData(ctx)
        fn = tool.as_mcp_tool_fn()
        result = await fn(
            {"session_id": SESSION_ID, "cell_id": CELL_1}  # type: ignore[arg-type]
        )
        assert isinstance(result, dict)
        assert result["data"]["code"] == "x = 1"


# ---------------------------------------------------------------------------
# TestGetCellOutputs
# ---------------------------------------------------------------------------
class TestGetCellOutputs:
    """GetCellOutputs returns visual + console output."""

    @pytest.mark.asyncio
    async def test_visual_and_console_output(self):
        visual = CellOutput(
            channel=CellChannel.OUTPUT,
            mimetype="text/html",
            data="<h1>Hello</h1>",
        )
        console = [
            CellOutput.stdout("print output"),
            CellOutput.stderr("warning message"),
        ]
        ctx = make_tool_context_with_session(
            cells={CELL_1: "print('hello')"},
            cell_notifications={
                CELL_1: make_cell_notification(
                    CELL_1, output=visual, console=console
                ),
            },
        )
        tool = GetCellOutputs(ctx)
        fn = tool.as_mcp_tool_fn()
        result = await fn(
            GetCellOutputArgs(session_id=SESSION_ID, cell_id=CELL_1)
        )
        assert isinstance(result, dict)
        assert result["status"] == "success"
        assert result["visual_output"]["visual_output"] == "<h1>Hello</h1>"
        assert result["visual_output"]["visual_mimetype"] == "text/html"
        assert "print output" in result["console_outputs"]["stdout"]
        assert "warning message" in result["console_outputs"]["stderr"]

    @pytest.mark.asyncio
    async def test_missing_cell_error(self):
        ctx = make_tool_context_with_session(cells={CELL_1: "x = 1"})
        tool = GetCellOutputs(ctx)
        fn = tool.as_mcp_tool_fn()
        with pytest.raises(ToolExecutionError, match="not found"):
            await fn(
                GetCellOutputArgs(session_id=SESSION_ID, cell_id="nonexistent")
            )

    @pytest.mark.asyncio
    async def test_dict_args_coercion(self):
        ctx = make_tool_context_with_session(
            cells={CELL_1: "x = 1"},
            cell_notifications={
                CELL_1: make_cell_notification(CELL_1),
            },
        )
        tool = GetCellOutputs(ctx)
        fn = tool.as_mcp_tool_fn()
        result = await fn(
            {"session_id": SESSION_ID, "cell_id": CELL_1}  # type: ignore[arg-type]
        )
        assert isinstance(result, dict)


# ---------------------------------------------------------------------------
# TestGetBatchCellOutputs
# ---------------------------------------------------------------------------
class TestGetBatchCellOutputs:
    """GetBatchCellOutputs returns outputs for multiple cells at once."""

    @pytest.mark.asyncio
    async def test_batch_outputs(self):
        visual_1 = CellOutput(
            channel=CellChannel.OUTPUT,
            mimetype="text/html",
            data="<h1>Cell 1</h1>",
        )
        visual_2 = CellOutput(
            channel=CellChannel.OUTPUT,
            mimetype="text/plain",
            data="Cell 2 output",
        )
        console_1 = [CellOutput.stdout("stdout from cell 1")]
        ctx = make_tool_context_with_session(
            cells={CELL_1: "x = 1", CELL_2: "y = 2"},
            cell_notifications={
                CELL_1: make_cell_notification(
                    CELL_1, output=visual_1, console=console_1
                ),
                CELL_2: make_cell_notification(CELL_2, output=visual_2),
            },
        )
        tool = GetBatchCellOutputs(ctx)
        fn = tool.as_mcp_tool_fn()
        result = await fn(
            GetBatchCellOutputsArgs(
                session_id=SESSION_ID, cell_ids=[CELL_1, CELL_2]
            )
        )
        assert isinstance(result, dict)
        assert result["status"] == "success"
        outputs = result["outputs"]
        assert CELL_1 in outputs
        assert CELL_2 in outputs
        assert (
            outputs[CELL_1]["visual_output"]["visual_output"]
            == "<h1>Cell 1</h1>"
        )
        assert (
            outputs[CELL_1]["visual_output"]["visual_mimetype"] == "text/html"
        )
        assert (
            "stdout from cell 1"
            in outputs[CELL_1]["console_outputs"]["stdout"]
        )
        assert (
            outputs[CELL_2]["visual_output"]["visual_output"]
            == "Cell 2 output"
        )

    @pytest.mark.asyncio
    async def test_batch_missing_cell_error(self):
        ctx = make_tool_context_with_session(
            cells={CELL_1: "x = 1"},
            cell_notifications={
                CELL_1: make_cell_notification(CELL_1),
            },
        )
        tool = GetBatchCellOutputs(ctx)
        fn = tool.as_mcp_tool_fn()
        with pytest.raises(ToolExecutionError, match="not found"):
            await fn(
                GetBatchCellOutputsArgs(
                    session_id=SESSION_ID, cell_ids=[CELL_1, "nonexistent"]
                )
            )

    @pytest.mark.asyncio
    async def test_batch_empty_cell_ids(self):
        ctx = make_tool_context_with_session(
            cells={CELL_1: "x = 1"},
            cell_notifications={
                CELL_1: make_cell_notification(CELL_1),
            },
        )
        tool = GetBatchCellOutputs(ctx)
        fn = tool.as_mcp_tool_fn()
        result = await fn(
            GetBatchCellOutputsArgs(session_id=SESSION_ID, cell_ids=[])
        )
        assert isinstance(result, dict)
        assert result["outputs"] == {}

    @pytest.mark.asyncio
    async def test_batch_dict_args_coercion(self):
        ctx = make_tool_context_with_session(
            cells={CELL_1: "x = 1"},
            cell_notifications={
                CELL_1: make_cell_notification(CELL_1),
            },
        )
        tool = GetBatchCellOutputs(ctx)
        fn = tool.as_mcp_tool_fn()
        result = await fn(
            {"session_id": SESSION_ID, "cell_ids": [CELL_1]}  # type: ignore[arg-type]
        )
        assert isinstance(result, dict)
        assert result["status"] == "success"


# ---------------------------------------------------------------------------
# TestGetNotebookErrors
# ---------------------------------------------------------------------------
class TestGetNotebookErrors:
    """GetNotebookErrors returns errors across cells."""

    @pytest.mark.asyncio
    async def test_errors_across_cells(self):
        error_output = make_error_output(
            [{"type": "SyntaxError", "msg": "invalid syntax"}]
        )
        ctx = make_tool_context_with_session(
            cells={
                CELL_1: "x ==== 1",
                CELL_2: "y = 2",
            },
            cell_notifications={
                CELL_1: make_cell_notification(CELL_1, output=error_output),
                CELL_2: make_cell_notification(CELL_2),
            },
        )
        tool = GetNotebookErrors(ctx)
        fn = tool.as_mcp_tool_fn()
        result = await fn(GetNotebookErrorsArgs(session_id=SESSION_ID))
        assert isinstance(result, dict)
        assert result["has_errors"] is True
        assert result["total_errors"] == 1
        assert result["total_cells_with_errors"] == 1
        assert len(result["cells"]) == 1
        assert result["cells"][0]["cell_id"] == CELL_1

    @pytest.mark.asyncio
    async def test_clean_notebook(self):
        ctx = make_tool_context_with_session(
            cells={CELL_1: "x = 1"},
            cell_notifications={
                CELL_1: make_cell_notification(CELL_1, status="idle"),
            },
        )
        tool = GetNotebookErrors(ctx)
        fn = tool.as_mcp_tool_fn()
        result = await fn(GetNotebookErrorsArgs(session_id=SESSION_ID))
        assert isinstance(result, dict)
        assert result["has_errors"] is False
        assert result["total_errors"] == 0
        assert result["cells"] == []

    @pytest.mark.asyncio
    async def test_dict_args_coercion(self):
        ctx = make_tool_context_with_session(
            cells={CELL_1: "x = 1"},
            cell_notifications={
                CELL_1: make_cell_notification(CELL_1),
            },
        )
        tool = GetNotebookErrors(ctx)
        fn = tool.as_mcp_tool_fn()
        result = await fn({"session_id": SESSION_ID})  # type: ignore[arg-type]
        assert isinstance(result, dict)


# ---------------------------------------------------------------------------
# TestGetTablesAndVariables
# ---------------------------------------------------------------------------
class TestGetTablesAndVariables:
    """GetTablesAndVariables returns filtered or unfiltered variables."""

    @pytest.mark.asyncio
    async def test_all_variables(self):
        ctx = make_tool_context_with_session(
            variable_values={
                "x": VariableValue(name="x", value="42", datatype="int"),
                "y": VariableValue(name="y", value="hello", datatype="str"),
            },
        )
        tool = GetTablesAndVariables(ctx)
        fn = tool.as_mcp_tool_fn()
        result = await fn(
            TablesAndVariablesArgs(session_id=SESSION_ID, variable_names=[])
        )
        assert isinstance(result, dict)
        assert result["status"] == "success"
        variables = result["variables"]
        assert "x" in variables
        assert "y" in variables
        # VariableValue is a msgspec struct — asdict() keeps it as-is
        x_var = variables["x"]
        assert x_var.value == "42"

    @pytest.mark.asyncio
    async def test_filtered_variables(self):
        ctx = make_tool_context_with_session(
            variable_values={
                "x": VariableValue(name="x", value="42", datatype="int"),
                "y": VariableValue(name="y", value="hello", datatype="str"),
            },
        )
        tool = GetTablesAndVariables(ctx)
        fn = tool.as_mcp_tool_fn()
        result = await fn(
            TablesAndVariablesArgs(session_id=SESSION_ID, variable_names=["x"])
        )
        assert isinstance(result, dict)
        variables = result["variables"]
        assert "x" in variables
        assert "y" not in variables

    @pytest.mark.asyncio
    async def test_dict_args_coercion(self):
        ctx = make_tool_context_with_session(
            variable_values={
                "x": VariableValue(name="x", value="1", datatype="int"),
            },
        )
        tool = GetTablesAndVariables(ctx)
        fn = tool.as_mcp_tool_fn()
        result = await fn(
            {"session_id": SESSION_ID, "variable_names": []}  # type: ignore[arg-type]
        )
        assert isinstance(result, dict)


# ---------------------------------------------------------------------------
# TestGetDatabaseTables
# ---------------------------------------------------------------------------
class TestGetDatabaseTables:
    """GetDatabaseTables returns an error when no connections exist."""

    @pytest.mark.asyncio
    async def test_no_connections_error(self):
        ctx = make_tool_context_with_session()
        tool = GetDatabaseTables(ctx)
        fn = tool.as_mcp_tool_fn()
        with pytest.raises(ToolExecutionError, match="No databases found"):
            await fn(GetDatabaseTablesArgs(session_id=SESSION_ID))


# ---------------------------------------------------------------------------
# TestLintNotebook
# ---------------------------------------------------------------------------
class TestLintNotebook:
    """LintNotebook lints a notebook via the tool wrapper."""

    @pytest.mark.asyncio
    async def test_lint_clean_notebook(self):
        from unittest.mock import AsyncMock, patch

        from marimo._ai._tools.tools.lint import LintNotebook, LintNotebookArgs

        ctx = make_tool_context_with_session(cells={CELL_1: "x = 1"})
        tool = LintNotebook(ctx)
        fn = tool.as_mcp_tool_fn()

        # Mock the RuleEngine to return no diagnostics
        with patch.object(
            tool, "handle", new_callable=AsyncMock
        ) as mock_handle:
            from marimo._ai._tools.tools.lint import (
                DiagnosticSummary,
                LintNotebookOutput,
            )

            mock_handle.return_value = LintNotebookOutput(
                summary=DiagnosticSummary(),
                diagnostics=[],
                next_steps=["No issues found - notebook is healthy!"],
            )
            result = await fn(LintNotebookArgs(session_id=SESSION_ID))
            assert isinstance(result, dict)
            assert result["summary"]["total_issues"] == 0


# ---------------------------------------------------------------------------
# TestMCPToolContract — cross-cutting contract tests
# ---------------------------------------------------------------------------
class TestMCPToolContract:
    """Cross-cutting tests: all tools return dicts, annotations correct."""

    def test_all_tools_have_mcp_fn(self):
        """Every registered tool can produce an as_mcp_tool_fn wrapper."""
        ctx = make_tool_context_with_session()
        for tool_cls in SUPPORTED_BACKEND_AND_MCP_TOOLS:
            tool = tool_cls(ctx)
            fn = tool.as_mcp_tool_fn()
            assert callable(fn), (
                f"{tool_cls.__name__}.as_mcp_tool_fn() is not callable"
            )

    def test_all_tools_have_annotations(self):
        """Every MCP wrapper has 'args' and 'return' annotations."""
        ctx = make_tool_context_with_session()
        for tool_cls in SUPPORTED_BACKEND_AND_MCP_TOOLS:
            tool = tool_cls(ctx)
            fn = tool.as_mcp_tool_fn()
            annotations = getattr(fn, "__annotations__", {})
            assert "args" in annotations, (
                f"{tool_cls.__name__} wrapper missing 'args' annotation"
            )
            assert "return" in annotations, (
                f"{tool_cls.__name__} wrapper missing 'return' annotation"
            )

    def test_all_tools_have_names(self):
        """Every tool has a non-empty name."""
        ctx = make_tool_context_with_session()
        for tool_cls in SUPPORTED_BACKEND_AND_MCP_TOOLS:
            tool = tool_cls(ctx)
            assert tool.name, f"{tool_cls.__name__} has empty name"

    def test_all_tools_have_descriptions(self):
        """Every tool has a non-empty description."""
        ctx = make_tool_context_with_session()
        for tool_cls in SUPPORTED_BACKEND_AND_MCP_TOOLS:
            tool = tool_cls(ctx)
            assert tool.description, (
                f"{tool_cls.__name__} has empty description"
            )

    @pytest.mark.asyncio
    async def test_dict_args_are_coerced_to_dataclasses(self):
        """Passing a dict to as_mcp_tool_fn wrapper coerces to dataclass."""
        ctx = make_tool_context_with_session(
            cells={CELL_1: "x = 1"},
            cell_notifications={
                CELL_1: make_cell_notification(CELL_1),
            },
        )
        tool = GetLightweightCellMap(ctx)
        fn = tool.as_mcp_tool_fn()
        # Should work with dict args (MCP SDK sends dicts)
        result = await fn({"session_id": SESSION_ID})  # type: ignore[arg-type]
        assert isinstance(result, dict)

    @pytest.mark.asyncio
    async def test_mcp_fn_returns_dict_not_dataclass(self):
        """The MCP wrapper should always return a plain dict, not a dataclass."""
        ctx = make_tool_context_with_session()
        tool = GetMarimoRules(ctx)
        fn = tool.as_mcp_tool_fn()
        result = await fn(EmptyArgs())
        assert isinstance(result, dict)
        assert not is_dataclass(result)
