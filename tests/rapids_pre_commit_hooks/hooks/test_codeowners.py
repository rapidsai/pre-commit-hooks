# SPDX-FileCopyrightText: Copyright (c) 2025-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from unittest.mock import Mock, patch

import pytest

from rapids_pre_commit_hooks.hooks import codeowners
from rapids_pre_commit_hooks import Linter
from rapids_pre_commit_hooks_test_utils import (
    parse_named_spans,
    zip_expected_warnings,
)

MOCK_REQUIRED_CODEOWNERS_LINES = [
    codeowners.RequiredCodeownersLine(
        file="CMakeLists.txt",
        owners=[
            codeowners.project_codeowners("cmake"),
        ],
    ),
    codeowners.RequiredCodeownersLine(
        file="pyproject.toml",
        owners=[
            codeowners.hard_coded_codeowners(
                {"rapidsai": "ci-codeowners", "NVIDIA": "adi-ci-codeowners"}
            ),
        ],
        allow_extra=True,
        after=["CMakeLists.txt"],
    ),
]

patch_required_codeowners_lines = patch(
    "rapids_pre_commit_hooks.hooks.codeowners.required_codeowners_lines",
    lambda _args: MOCK_REQUIRED_CODEOWNERS_LINES,
)


@pytest.mark.parametrize(
    ["content", "skip"],
    [
        pytest.param(
            """\
            > filename @owner1 @owner2
            : ~~~~~~~~filename
            :          ~~~~~~~owners.0.span
            :         ~~~~~~~~owners.0.span_with_leading_whitespace
            :                  ~~~~~~~owners.1.span
            :                 ~~~~~~~~owners.1.span_with_leading_whitespace
            """,
            0,
            id="basic",
        ),
        pytest.param(
            """\
            > filename @owner1 @owner2
            : ~~~~~~~~filename
            :          ~~~~~~~owners.0.span
            :         ~~~~~~~~owners.0.span_with_leading_whitespace
            :                  ~~~~~~~owners.1.span
            :                 ~~~~~~~~owners.1.span_with_leading_whitespace
            """,
            1,
            id="skip",
        ),
        pytest.param(
            # Spans are deliberately misaligned because of the \t
            """\
            > filename\t @owner1  @owner2  # Comment
            : ~~~~~~~~filename
            :           ~~~~~~~owners.0.span
            :         ~~~~~~~~~owners.0.span_with_leading_whitespace
            :                    ~~~~~~~owners.1.span
            :                  ~~~~~~~~~owners.1.span_with_leading_whitespace
            """,
            0,
            id="whitespace-and-comment",
        ),
        pytest.param(
            # Spans are deliberately misaligned because of the escaped
            # backslashes
            """\
            > file\\ name @owner\\ 1 @owner\\ 2
            : ~~~~~~~~~~filename
            :            ~~~~~~~~~owners.0.span
            :           ~~~~~~~~~~owners.0.span_with_leading_whitespace
            :                      ~~~~~~~~~owners.1.span
            :                     ~~~~~~~~~~owners.1.span_with_leading_whitespace
            """,  # noqa: E501
            0,
            id="backslashes",
        ),
        pytest.param(
            "",
            0,
            id="empty",
        ),
        pytest.param(
            "> # comment",
            0,
            id="empty-with-comment",
        ),
    ],
)
def test_parse_codeowners_line(content, skip):
    content, spans = parse_named_spans(content, root_type=dict)
    try:
        filename = spans["filename"]
        owners = spans["owners"]
    except KeyError:
        codeowners_line = None
    else:
        codeowners_line = codeowners.CodeownersLine(
            file=codeowners.FilePattern(
                filename=content[slice(*filename)],
                span=tuple(c + skip for c in filename),
            ),
            owners=[
                codeowners.Owner(
                    owner=content[slice(*owner["span"])],
                    span=tuple(c + skip for c in owner["span"]),
                    span_with_leading_whitespace=tuple(
                        c + skip for c in owner["span_with_leading_whitespace"]
                    ),
                )
                for owner in owners
            ],
        )
    assert codeowners.parse_codeowners_line(content, skip) == codeowners_line


@pytest.mark.parametrize(
    ["content", "org", "warnings"],
    [
        pytest.param(
            """\
            > CMakeLists.txt @rapidsai/cudf-cmake-codeowners
            : ~~~~~~~~~~~~~~filename
            """,
            "rapidsai",
            [],
            id="good",
        ),
        pytest.param(
            """\
            > CMakeLists.txt @someone-else  # comment
            : ~~~~~~~~~~~~~~filename
            : ~~~~~~~~~~~~~~warnings.0.warning
            :               ~~~~~~~~~~~~~~warnings.0.replacements.0
            :                             ^warnings.0.replacements.1
            """,
            "rapidsai",
            [
                {
                    "warning": "file 'CMakeLists.txt' has incorrect owners",
                    "replacements": [
                        "",
                        " @rapidsai/cudf-cmake-codeowners",
                    ],
                },
            ],
            id="wrong-owner",
        ),
        pytest.param(
            """\
            > CMakeLists.txt @someone-else @rapidsai/cudf-cmake-codeowners
            : ~~~~~~~~~~~~~~filename
            : ~~~~~~~~~~~~~~warnings.0.warning
            :               ~~~~~~~~~~~~~~warnings.0.replacements.0
            """,
            "rapidsai",
            [
                {
                    "warning": "file 'CMakeLists.txt' has incorrect owners",
                    "replacements": [
                        "",
                    ],
                },
            ],
            id="extraneous-owner",
        ),
        pytest.param(
            """\
            > pyproject.toml @someone-else @rapidsai/ci-codeowners
            : ~~~~~~~~~~~~~~filename
            """,
            "rapidsai",
            [],
            id="extraneous-owner-allow-extra",
        ),
        pytest.param(
            """\
            > CMakeLists.txt @NVIDIA/cudf-cmake-codeowners
            : ~~~~~~~~~~~~~~filename
            """,
            "NVIDIA",
            [],
            id="nvidia-org-cmake",
        ),
        pytest.param(
            """\
            > CMakeLists.txt @rapidsai/cudf-cmake-codeowners
            : ~~~~~~~~~~~~~~filename
            : ~~~~~~~~~~~~~~warnings.0.warning
            :               ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~warnings.0.replacements.0
            :                                               ^warnings.0.replacements.1
            """,  # noqa: E501
            "NVIDIA",
            [
                {
                    "warning": "file 'CMakeLists.txt' has incorrect owners",
                    "replacements": [
                        "",
                        " @NVIDIA/cudf-cmake-codeowners",
                    ],
                },
            ],
            id="nvidia-org-cmake-wrong-owner",
        ),
        pytest.param(
            """\
            > pyproject.toml @NVIDIA/adi-ci-codeowners
            : ~~~~~~~~~~~~~~filename
            """,
            "NVIDIA",
            [],
            id="nvidia-org-ci",
        ),
        pytest.param(
            """\
            > pyproject.toml @rapidsai/ci-codeowners
            : ~~~~~~~~~~~~~~filename
            : ~~~~~~~~~~~~~~warnings.0.warning
            :                                       ^warnings.0.replacements.0
            """,
            "NVIDIA",
            [
                {
                    "warning": "file 'pyproject.toml' has incorrect owners",
                    "replacements": [
                        " @NVIDIA/adi-ci-codeowners",
                    ],
                },
            ],
            id="nvidia-org-ci-wrong-owner",
        ),
    ],
)
@patch_required_codeowners_lines
def test_check_codeowners_line(content, org, warnings):
    content, spans = parse_named_spans(content)
    codeowners_line = codeowners.parse_codeowners_line(content, 0)
    linter = Linter(".github/CODEOWNERS", content, "verify-codeowners")
    found_files = []
    codeowners.check_codeowners_line(
        linter,
        Mock(org=org, project_prefix="cudf"),
        codeowners_line,
        found_files,
    )
    assert linter.warnings == zip_expected_warnings(
        spans.get("warnings", []), warnings
    )
    assert found_files == [
        (line, spans["filename"])
        for line in MOCK_REQUIRED_CODEOWNERS_LINES
        if line.file == codeowners_line.file.filename
    ]


@pytest.mark.parametrize(
    ["content", "warnings"],
    [
        pytest.param(
            """\
            +
            + CMakeLists.txt @rapidsai/cudf-cmake-codeowners
            + pyproject.toml @rapidsai/ci-codeowners
            """,
            [],
            id="good",
        ),
        pytest.param(
            """\
            +
            + CMakeLists.txt @someone-else
            : ~~~~~~~~~~~~~~0.warning
            :               ~~~~~~~~~~~~~~0.replacements.0
            :                             ^0.replacements.1
            + pyproject.toml @rapidsai/ci-codeowners
            """,
            [
                {
                    "warning": "file 'CMakeLists.txt' has incorrect owners",
                    "notes": [],
                    "replacements": [
                        "",
                        " @rapidsai/cudf-cmake-codeowners",
                    ],
                },
            ],
            id="wrong-owners",
        ),
        pytest.param(
            """\
            +
            : ^0.warning
            + pyproject.toml @rapidsai/ci-codeowners
            :                                        ^0.replacements.0
            """,
            [
                {
                    "warning": "missing required codeowners",
                    "notes": [],
                    "replacements": [
                        "CMakeLists.txt @rapidsai/cudf-cmake-codeowners\n",
                    ],
                },
            ],
            id="missing-files",
        ),
        pytest.param(
            """\
            +
            : ^0.warning
            > pyproject.toml @rapidsai/ci-codeowners
            :                                       ^0.replacements.0
            """,
            [
                {
                    "warning": "missing required codeowners",
                    "notes": [],
                    "replacements": [
                        "\nCMakeLists.txt @rapidsai/cudf-cmake-codeowners\n",
                    ],
                },
            ],
            id="missing-files-no-newline",
        ),
        pytest.param(
            """\
            +
            + pyproject.toml @rapidsai/ci-codeowners
            : ~~~~~~~~~~~~~~0.warning
            + CMakeLists.txt @rapidsai/cudf-cmake-codeowners
            : ~~~~~~~~~~~~~~0.notes.0
            """,
            [
                {
                    "warning": "file 'pyproject.toml' should come after "
                    "'CMakeLists.txt'",
                    "notes": [
                        "file 'CMakeLists.txt' is here",
                    ],
                    "replacements": [],
                },
            ],
            id="wrong-order",
        ),
    ],
)
@patch_required_codeowners_lines
def test_check_codeowners(content, warnings):
    content, spans = parse_named_spans(content, root_type=list)
    linter = Linter(".github/CODEOWNERS", content, "verify-codeowners")
    codeowners.check_codeowners(
        linter, Mock(org="rapidsai", project_prefix="cudf")
    )
    assert linter.warnings == zip_expected_warnings(spans, warnings)


def test_cmake_codeowners_must_come_after_cpp_and_python():
    content, spans = parse_named_spans(
        """\
        + CMakeLists.txt @rapidsai/cudf-cmake-codeowners
        : ~~~~~~~~~~~~~~0.warning
        : ~~~~~~~~~~~~~~3.warning
        + **/cmake/ @rapidsai/cudf-cmake-codeowners
        : ~~~~~~~~~1.warning
        : ~~~~~~~~~4.warning
        + *.cmake @rapidsai/cudf-cmake-codeowners
        : ~~~~~~~2.warning
        : ~~~~~~~5.warning
        + cpp/ @rapidsai/cudf-cpp-codeowners
        : ~~~~0.notes.0
        : ~~~~1.notes.0
        : ~~~~2.notes.0
        + python/ @rapidsai/cudf-python-codeowners
        : ~~~~~~~3.notes.0
        : ~~~~~~~4.notes.0
        : ~~~~~~~5.notes.0
        """,
        root_type=list,
    )
    linter = Linter(".github/CODEOWNERS", content, "verify-codeowners")
    codeowners.check_codeowners(
        linter,
        Mock(
            org="rapidsai",
            project_prefix="cudf",
            ci=False,
            packaging=False,
            cpp=True,
            python=True,
            cmake=True,
        ),
    )
    assert linter.warnings == zip_expected_warnings(
        spans,
        [
            *(
                {
                    "warning": f"file '{filename}' should come after 'cpp/'",
                    "notes": ["file 'cpp/' is here"],
                    "replacements": [],
                }
                for filename in ["CMakeLists.txt", "**/cmake/", "*.cmake"]
            ),
            *(
                {
                    "warning": f"file '{filename}' should come after "
                    "'python/'",
                    "notes": ["file 'python/' is here"],
                    "replacements": [],
                }
                for filename in ["CMakeLists.txt", "**/cmake/", "*.cmake"]
            ),
        ],
    )
