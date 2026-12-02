# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import argparse
import re
from textwrap import dedent

import tomlkit
import tomlkit.exceptions

from .. import Linter, LintMain
from ..utils.toml import find_value_span

RAPIDS_LICENSE: str = "Apache-2.0"
ACCEPTABLE_LICENSES: set[str] = {
    RAPIDS_LICENSE,
    "BSD-3-Clause",
}

AGENT_INSTRUCTIONS_PRELUDE = """\
RAPIDS projects are almost always licensed under the Apache 2.0 license and
should be marked accordingly. Some RAPIDS projects (such as ucxx) are licensed
under the BSD 3-clause license.
"""


def agent_instructions_project_table_order() -> str:
    return dedent("""\
    In order for verify-pyproject-license to work properly, the [project] table
    must come before any [project.*] subtables, and there must not be any other
    tables interleaved among them. Rearrange the tables to fit these criteria.
    """)


def agent_instructions_unrecognized_license_text(license_value: str) -> str:
    return AGENT_INSTRUCTIONS_PRELUDE + (
        dedent("""\


        This project incorrectly uses an inline table with the "text ="
        convention and the following unrecognized license:

        """)
        + re.sub(r"^|\n", r"\g<0>  ", license_value)
        + f'\n\nReplace the inline table with "{RAPIDS_LICENSE}".'
    )


def agent_instructions_license_without_text() -> str:
    return AGENT_INSTRUCTIONS_PRELUDE + dedent(f"""\


    This project incorrectly uses an inline table. Replace the inline table
    with "{RAPIDS_LICENSE}".
    """)


def agent_instructions_unrecognized_license(license_value: str) -> str:
    return AGENT_INSTRUCTIONS_PRELUDE + (
        dedent("""\


        This project uses the following unrecognized license:

        """)
        + re.sub(r"^|\n", r"\g<0>  ", license_value)
        + f'\n\nReplace the license with "{RAPIDS_LICENSE}".'
    )


def check_pyproject_license(linter: Linter, _args: argparse.Namespace) -> None:
    document = tomlkit.loads(linter.content)
    try:
        # by default, assume the linter needs to add the [project] table
        add_project_table = True
        project_table = document["project"]

        # If there are other non-[project*] tables between the first [project*]
        # and the last one, tomlkit will return an OutOfOrderTableProxy object.
        #
        # Assume this order was unintentional (there's no functional reason to
        # interleave tables like this) and just emit a warning saying this
        # should be fixed.
        #
        # This is easier than having to special-case OutOfOrderTableProxy in
        # the replacement / appending code, and also enforces a bit more
        # standardization in pyproject.toml files (a good thing on its own!).
        if isinstance(project_table, tomlkit.container.OutOfOrderTableProxy):
            span = (len(linter.content), len(linter.content))
            linter.add_warning(
                span,
                (
                    "[project] table should precede all other [project.*] "
                    "tables and all [project.*] tables should be grouped "
                    "together"
                ),
            ).add_agent_instructions(agent_instructions_project_table_order())
            return

        add_project_table = project_table.is_super_table()  # type: ignore[union-attr]
        license_value = project_table["license"]  # type: ignore[index]
    except tomlkit.exceptions.NonExistentKey:
        newline = linter.lines.newline_style
        pos = len(linter.content)
        text = (
            f"license = {tomlkit.string(RAPIDS_LICENSE).as_string()}{newline}"
        )
        if add_project_table:
            text = f"[project]{newline}{text}"
        else:
            # tomlkit inserts a newline before an appended key at an
            # unterminated EOF. Map its offset back into the original file.
            table_end, _ = find_value_span(document, ("project",), append=True)
            pos = min(table_end, pos)

        if pos and linter.content[pos - 1] not in "\r\n":
            text = newline + text
        span = (pos, pos)
        linter.add_warning(
            span, f'add project.license with value "{RAPIDS_LICENSE}"'
        ).add_replacement(span, text)
        return

    # handle case where the license is still in
    # "license = { text = 'something' }" form
    if isinstance(license_value, tomlkit.items.InlineTable):
        span = find_value_span(document, ("project", "license"), append=False)
        if license_value := document["project"]["license"].get("text", None):  # type: ignore[index, union-attr]
            slugified_license_value = re.sub(
                r"\s+", "-", str(license_value).strip()
            )
            if slugified_license_value in ACCEPTABLE_LICENSES:
                linter.add_warning(
                    span, f'license should be "{slugified_license_value}"'
                ).add_replacement(
                    span,
                    f"{tomlkit.string(slugified_license_value).as_string()}",
                )
            else:
                linter.add_warning(
                    span,
                    f'license should be "{RAPIDS_LICENSE}"'
                    + f', got license = {{ text = "{license_value}" }}',
                ).add_agent_instructions(
                    agent_instructions_unrecognized_license_text(
                        str(license_value)
                    )
                )
        else:
            linter.add_warning(
                span, f'license should be "{RAPIDS_LICENSE}"'
            ).add_agent_instructions(agent_instructions_license_without_text())
        return

    if license_value not in ACCEPTABLE_LICENSES:
        span = find_value_span(document, ("project", "license"), append=False)
        slugified_license_value = re.sub(
            r"\s+", "-", str(license_value).strip()
        )
        if slugified_license_value in ACCEPTABLE_LICENSES:
            linter.add_warning(
                span,
                f'license should be "{slugified_license_value}"'
                + f', got "{license_value}"',
            ).add_replacement(
                span,
                f"{tomlkit.string(slugified_license_value).as_string()}",
            )
            return

        linter.add_warning(
            span, f'license should be "{RAPIDS_LICENSE}"'
        ).add_agent_instructions(
            agent_instructions_unrecognized_license(str(license_value))
        )


def main() -> None:
    m = LintMain("verify-pyproject-license")
    m.argparser.description = "Verify that pyproject.toml has the correct "
    f'license ("{RAPIDS_LICENSE}").'
    with m.execute() as ctx:
        ctx.add_check(check_pyproject_license)


if __name__ == "__main__":
    main()
