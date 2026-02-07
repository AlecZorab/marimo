# Copyright 2026 Marimo. All rights reserved.
from __future__ import annotations

from dataclasses import dataclass, field

from marimo._ai._tools.base import ToolBase
from marimo._ai._tools.types import SuccessResult, ToolGuidelines
from marimo._types.ids import SessionId


@dataclass
class GetDependencyGraphArgs:
    session_id: SessionId


@dataclass
class VariableOwnership:
    """A variable with its declaring and consuming cells."""

    name: str
    declared_by: list[str]
    used_by: list[str]


@dataclass
class GetDependencyGraphOutput(SuccessResult):
    variables: list[VariableOwnership] = field(default_factory=list)
    total_variables: int = 0


class GetDependencyGraph(
    ToolBase[GetDependencyGraphArgs, GetDependencyGraphOutput]
):
    """
    Get the dependency graph for a notebook session.

    Returns all variable declarations with their declaring and consuming cells,
    enabling understanding of the dataflow between cells.

    Returns:
        A success result containing variables with ownership (declared_by, used_by) and total count.
    """

    guidelines = ToolGuidelines(
        when_to_use=[
            "Before creating or editing cells to check for variable name conflicts",
            "To understand the dataflow and dependencies between cells",
            "To find which cells define or consume a particular variable",
        ],
        prerequisites=[
            "You must have a valid session id from an active notebook",
        ],
    )

    def handle(self, args: GetDependencyGraphArgs) -> GetDependencyGraphOutput:
        session = self.context.get_session(args.session_id)
        session_view = session.session_view
        notifications = session_view.variable_notifications.variables

        variables = [
            VariableOwnership(
                name=var.name,
                declared_by=list(var.declared_by),
                used_by=list(var.used_by),
            )
            for var in notifications
        ]

        return GetDependencyGraphOutput(
            variables=variables,
            total_variables=len(variables),
        )
