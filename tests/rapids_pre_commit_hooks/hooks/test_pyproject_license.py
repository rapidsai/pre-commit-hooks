# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from unittest.mock import Mock

import pytest
import tomlkit

from rapids_pre_commit_hooks.hooks import pyproject_license
from rapids_pre_commit_hooks import LintWarning, Linter, Replacement
from rapids_pre_commit_hooks_test_utils import (
    has_replacements_or_agent_instructions,
    parse_named_spans,
)


@pytest.mark.parametrize(
    ["content", "message", "replacement_text"],
    [
        # unrecognized license in "= { text = ... }" format
        # that only differs from an acceptable one
        # by internal whitespace should cause a warning and replacement
        pytest.param(
            """\
            + [project]
            + license = { text = "Apache-2.0" }
            :           ~~~~~~~~~~~~~~~~~~~~~~~warning
            :           ~~~~~~~~~~~~~~~~~~~~~~~replacement
            """,
            'license should be "Apache-2.0"',
            '"Apache-2.0"',
            id="license-subtable-with-text-correct-license",
        ),
        # unrecognized license in "= { text = ... }" format should result
        # in a warning
        pytest.param(
            """\
            + [project]
            + license = { text = "BSD" }
            :           ~~~~~~~~~~~~~~~~warning
            """,
            'license should be "Apache-2.0", got license = { text = "BSD" }',  # noqa: E501
            None,
            id="license-subtable-with-text-wrong-license",
        ),
        # the presence of other fields in [project] which begin with 'license'
        # should not result in any warnings or replacements
        pytest.param(
            """\
            + [project]
            + license = 'Apache-2.0'
            + license-files = ["LICENSE"]
            """,
            None,
            None,
            id="license-other-licensey-fields-present",
        ),
        # each of the acceptable licenses, expressed in PEP 639 format,
        # should not generate any warnings or replacements
        *(
            pytest.param(
                f"""\
                + [project]
                + license = {tomlkit.string(license).as_string()}
                """,
                None,
                None,
                id=f"license-correct-{license}",
            )
            for license in pyproject_license.ACCEPTABLE_LICENSES
        ),
        # an acceptable license in single quotes, expressed in PEP 639 form,
        # should not generate any warnings or replacements
        pytest.param(
            """\
            + [project]
            + license = 'Apache-2.0'
            """,
            None,
            None,
            id="license-correct-single-quotes",
        ),
        # an acceptable license in single quotes, expressed in PEP 639 form,
        # should not generate any warnings or replacements and same-line
        # comments should be preserved
        pytest.param(
            """\
            + [project]
            + license = 'Apache-2.0'  # the alphabetically best license
            """,
            None,
            None,
            id="license-correct-comment-same-line",
        ),
        # a license in PEP 639 form that only differs from an acceptable one
        # by internal whitespace should cause a warning and a replacement
        pytest.param(
            """\
            + [project]
            + license = 'Apache 2.0'
            :           ~~~~~~~~~~~~warning
            :           ~~~~~~~~~~~~replacement
            """,
            'license should be "Apache-2.0", got "Apache 2.0"',
            '"Apache-2.0"',
            id="license-internal-whitespace",
        ),
        # a license in PEP 639 form that only differs from an acceptable one
        # by internal whitespace should cause a warning and a replacement, and
        # the replacement should preserves same-line comments
        pytest.param(
            """\
            + [project]
            + license = 'Apache 2.0'  # alphabetically best license
            :           ~~~~~~~~~~~~warning
            :           ~~~~~~~~~~~~replacement
            """,
            'license should be "Apache-2.0", got "Apache 2.0"',
            '"Apache-2.0"',
            id="license-internal-whitespace-comment-same-line",
        ),
        # a license in PEP 639 form that only differs from an acceptable one
        # by internal whitespace should cause a warning and a replacement, and
        # the replacement should preserves same-line comments
        pytest.param(
            """\
            + [project]
            + license-files = [
            +   "LICENSE",
            +   "thirdparty/OTHER_LICENSE"
            + ]
            + license = 'Apache 2.0'  # alphabetically best license
            :           ~~~~~~~~~~~~warning
            :           ~~~~~~~~~~~~replacement
            """,
            'license should be "Apache-2.0", got "Apache 2.0"',
            '"Apache-2.0"',
            id="license-internal-whitespace-other-licensey-fields",
        ),
        # a license in PEP 639 form that only differs from an acceptable one
        # by leading whitespace (including multiple characters) should cause
        # a warning and a replacement
        pytest.param(
            """\
            + [project]
            + license = '   Apache-2.0'
            :           ~~~~~~~~~~~~~~~warning
            :           ~~~~~~~~~~~~~~~replacement
            """,
            'license should be "Apache-2.0", got "   Apache-2.0"',
            '"Apache-2.0"',
            id="license-leading-whitespace",
        ),
        # a license in PEP 639 form that only differs from an acceptable one
        # by trailing whitespace (including multiple characters) should cause
        # a warning and a replacement
        pytest.param(
            """\
            + [project]
            + license = 'Apache-2.0   '
            :           ~~~~~~~~~~~~~~~warning
            :           ~~~~~~~~~~~~~~~replacement
            """,
            'license should be "Apache-2.0", got "Apache-2.0   "',
            '"Apache-2.0"',
            id="license-trailing-whitespace",
        ),
        # Apache-2.0 license should be added to a file
        # totally missing [project] table
        pytest.param(
            """\
            + [build-system]
            + requires = ["scikit-build-core"]
            :                                  ^warning
            :                                  ^replacement
            """,
            'add project.license with value "Apache-2.0"',
            '[project]\nlicense = "Apache-2.0"\n',
            id="no-project-table",
        ),
        # Apache-2.0 license should be added to a file with [project] table
        # but no 'license' key
        pytest.param(
            """\
            + [project]
            + name = "test-project"
            +
            : ^warning
            : ^replacement
            + [build-system]
            + requires = ["scikit-build-core"]
            """,
            'add project.license with value "Apache-2.0"',
            'license = "Apache-2.0"\n',
            id="project-table-no-license-key",
        ),
        # Apache-2.0 license should be correctly added to a file with
        # [project] table and other [project.*] tables
        pytest.param(
            """\
            + [project]
            + name = "test-project"
            +
            : ^warning
            : ^replacement
            + [project.optional-dependencies]
            + test = ["pytest"]
            """,
            'add project.license with value "Apache-2.0"',
            'license = "Apache-2.0"\n',
            id="project-table-and-project-subtables",
        ),
        # Linter should warn about interleaved [project*] tables
        pytest.param(
            """\
            + [project]
            + name = "test-project"
            +
            + [tool.ruff]
            + line-length = 88
            +
            + [project.optional-dependencies]
            + test = ["pytest"]
            :                   ^warning
            """,
            (
                "[project] table should precede all other [project.*] tables "
                "and all [project.*] tables should be grouped together"
            ),
            None,
            id="project-table-and-non-contiguous-subtables",
        ),
        # Apache-2.0 license should be correctly added to a file with
        # [project.*] tables but no [project] table
        pytest.param(
            """\
            + [project.optional-dependencies]
            + test = ["pytest"]
            :                   ^warning
            :                   ^replacement
            """,
            'add project.license with value "Apache-2.0"',
            '[project]\nlicense = "Apache-2.0"\n',
            id="project-subtable-no-project-table",
        ),
        # a file without a final newline should get the new [project] table
        # on a line of its own
        pytest.param(
            """\
            + [build-system]
            > requires = []
            :              ^warning
            :              ^replacement
            """,
            'add project.license with value "Apache-2.0"',
            '\n[project]\nlicense = "Apache-2.0"\n',
            id="no-project-table-no-final-newline",
        ),
        # the same for a license key appended to a [project] table that ends
        # the file without a final newline
        pytest.param(
            """\
            + [project]
            > name = "demo"
            :              ^warning
            :              ^replacement
            """,
            'add project.license with value "Apache-2.0"',
            '\nlicense = "Apache-2.0"\n',
            id="project-table-no-final-newline",
        ),
        # a final comment without a newline must not swallow the new table
        pytest.param(
            """\
            > # package metadata
            :                   ^warning
            :                   ^replacement
            """,
            'add project.license with value "Apache-2.0"',
            '\n[project]\nlicense = "Apache-2.0"\n',
            id="comment-no-final-newline",
        ),
        # tomlkit indents keys appended to an indented [project] table; the
        # insertion point must stay before the next table header
        pytest.param(
            """\
            +  [project]
            + name = "demo"
            + [build-system]
            : ^warning
            : ^replacement
            > requires = []
            """,
            'add project.license with value "Apache-2.0"',
            'license = "Apache-2.0"\n',
            id="indented-project-table",
        ),
    ],
)
def test_check_pyproject_license(
    content,
    message,
    replacement_text,
):
    content, spans = parse_named_spans(content)
    linter = Linter("pyproject.toml", content, "verify-pyproject-license")
    pyproject_license.check_pyproject_license(linter, Mock())

    assert linter.warnings == (
        []
        if message is None
        else [
            LintWarning(
                spans["warning"],
                message,
                replacements=[]
                if replacement_text is None
                else [Replacement(spans["replacement"], replacement_text)],
            )
        ]
    )
    assert has_replacements_or_agent_instructions(linter.warnings)
