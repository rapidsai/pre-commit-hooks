# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import contextlib
from dataclasses import dataclass, field
from textwrap import dedent
from typing import Any, Optional, TYPE_CHECKING

import yaml
from packaging.requirements import InvalidRequirement, Requirement

from ...utils.dependencies_yaml import Handler
from ...utils.yaml import (
    Anchor,
    is_reference_anchor,
    preserve_anchor,
    quote_string,
)

if TYPE_CHECKING:
    from collections.abc import Generator

    from ... import Linter


def agent_instructions_constraints_with_extras(*, other_types, anchor) -> str:
    reasons: list[str] = []
    if other_types:
        reasons.append(
            "this package is in a list that contains other output types "
            "besides constraints"
        )
    if anchor:
        reasons.append("this package has an anchor reference")
    reason = ", and ".join(reasons).capitalize()
    options_list = [
        (
            "Change the anchor reference to an explicit package specifier "
            f"without extras{" if they're not needed" if other_types else ''}."
            if anchor
            else "Remove the extras if they're not needed."
        )
    ]
    if other_types:
        options_list.append(
            dedent("""\
            Remove the constraints output type from this list, keep the package
            specifier as it is in this list, and add the entire list of package
            specifiers, stripped of extras, to either a new list or an existing
            list that only has constraints output.
            """)
        )
    options_text = (
        dedent(
            """\
            You have several options for addressing this problem, including but
            not limited to:

            """
        )
        + "\n\n".join(
            f"{i + 1}. {item}" for i, item in enumerate(options_list)
        )
        if len(options_list) > 1
        else options_list[0]
    )
    return (
        dedent(
            f"""\
            Packages in a constraints output may not have extras. {reason}, so
            the extras cannot be automatically removed without potentially
            affecting correctness. """
        )
        + options_text
    )


class ConstraintsWithExtrasHandler(Handler):
    @dataclass
    class ItemContext:
        output_types: "dict[str, yaml.Node]" = field(default_factory=dict)
        packages: "list[tuple[yaml.ScalarNode, Requirement, Optional[Anchor]]]" = field(  # noqa: E501
            default_factory=list
        )

    @dataclass
    class PackagesContext:
        parent_context: "ConstraintsWithExtrasHandler.ItemContext"
        is_reference: bool

    def __init__(self, linter: "Linter") -> None:
        self.linter = linter

    @contextlib.contextmanager
    def handle_common_item(
        self,
        common_context: Any,  # noqa: ARG002
        item: "yaml.Node",  # noqa: ARG002
    ) -> "Generator[ConstraintsWithExtrasHandler.ItemContext]":
        context = self.ItemContext()
        yield context

        if "constraints" not in context.output_types:
            return
        for node, req, anchor in context.packages:
            span = (node.start_mark.index, node.end_mark.index)
            warning = self.linter.add_warning(
                span,
                f'package "{req.name}" has extras in a constraints '
                "dependency set",
            )
            constraints_node = context.output_types["constraints"]
            warning.add_note(
                (
                    constraints_node.start_mark.index,
                    constraints_node.end_mark.index,
                ),
                "the constraints output type does not support extras",
            )
            for output_type, output_node in context.output_types.items():
                if output_type != "constraints":
                    warning.add_note(
                        (
                            output_node.start_mark.index,
                            output_node.end_mark.index,
                        ),
                        f"separate the constraints and {output_type} "
                        "dependency lists to preserve extras",
                    )
            other_types = context.output_types.keys() != {"constraints"}
            if not other_types and not (is_reference_anchor(anchor)):
                req.extras.clear()
                warning.add_replacement(
                    span,
                    preserve_anchor(
                        quote_string(str(req), node.style), anchor
                    ),
                )
            else:
                warning.add_agent_instructions(
                    agent_instructions_constraints_with_extras(
                        other_types=other_types,
                        anchor=is_reference_anchor(anchor),
                    )
                )

    def handle_specific_item(
        self,
        specific_context: Any,
        item: "yaml.Node",
    ) -> (
        "contextlib.AbstractContextManager["
        "ConstraintsWithExtrasHandler.ItemContext]"
    ):
        return self.handle_common_item(specific_context, item)

    def handle_output_type(
        self,
        output_types_context: "ConstraintsWithExtrasHandler.ItemContext",
        item: "yaml.Node",
    ) -> None:
        output_types_context.output_types[item.value] = item

    def handle_packages(
        self,
        common_or_matrices_item_context: (
            "ConstraintsWithExtrasHandler.ItemContext"
        ),
        anchor: "Optional[Anchor]",
        key: "yaml.Node",  # noqa: ARG002
        value: "yaml.Node",  # noqa: ARG002
    ) -> (
        "contextlib.nullcontext[ConstraintsWithExtrasHandler.PackagesContext]"
    ):
        return contextlib.nullcontext(
            self.PackagesContext(
                common_or_matrices_item_context, is_reference_anchor(anchor)
            )
        )

    def handle_package(
        self,
        packages_context: "ConstraintsWithExtrasHandler.PackagesContext",
        anchor: "Optional[Anchor]",
        item: "yaml.ScalarNode",
    ) -> None:
        if packages_context.is_reference:
            return
        try:
            req = Requirement(item.value)
        except InvalidRequirement:
            return
        if req.extras:
            packages_context.parent_context.packages.append(
                (item, req, anchor)
            )
