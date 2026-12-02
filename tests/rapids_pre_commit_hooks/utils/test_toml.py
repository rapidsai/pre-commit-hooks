# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import pytest
import tomlkit

from rapids_pre_commit_hooks.utils.toml import find_value_span
from rapids_pre_commit_hooks_test_utils import parse_named_spans


@pytest.mark.parametrize(
    ["key", "append"],
    [
        pytest.param(
            ("table", "key1"),
            False,
            id="string-value",
        ),
        pytest.param(
            ("table", "literal"),
            False,
            id="literal-string-value",
        ),
        pytest.param(
            ("table", "multiline_basic"),
            False,
            id="multiline-basic-string-value",
        ),
        pytest.param(
            ("table", "multiline_literal"),
            False,
            id="multiline-literal-string-value",
        ),
        pytest.param(
            ("table", "key2"),
            False,
            id="int-value",
        ),
        pytest.param(
            ("table", "key3"),
            False,
            id="subtable",
        ),
        pytest.param(
            ("table", "key3", "nested"),
            False,
            id="subtable-nested",
        ),
        pytest.param(
            ("table", "key4"),
            False,
            id="inline-comments",
        ),
        pytest.param(
            ("table",),
            False,
            id="table",
        ),
        pytest.param(
            ("table",),
            True,
            id="append",
        ),
        pytest.param(
            ("table2",),
            False,
            id="table2",
        ),
        pytest.param(
            ("table_indented",),
            True,
            id="table_indented",
        ),
    ],
)
def test_find_value_span(key, append):
    content, spans = parse_named_spans(
        """\
        + [table]
        + key1 = "value"
        : >table._value
        :        ~~~~~~~table.key1._value
        + literal = 'value'
        :           ~~~~~~~table.literal._value
        + multiline_basic = \"\"\"first
        :                   >table.multiline_basic._value
        + second\"\"\"
        :          !table.multiline_basic._value # This matches the escaped
        :                                        # quotes above
        + multiline_literal = '''first
        :                     >table.multiline_literal._value
        + second'''
        :          !table.multiline_literal._value
        + key2 = 42
        :        ~~table.key2._value
        + key3 = { nested = "value" }
        :        ~~~~~~~~~~~~~~~~~~~~table.key3._value
        :                   ~~~~~~~table.key3.nested._value
        + key4 = "beep-boop" # and a trailing comment
        :        ~~~~~~~~~~~table.key4._value
        +
        : ^table._append
        + [table2]
        : !table._value
        + key = "value"
        : ~~~~~~~~~~~~~~table2._value
        +  [table_indented]
        + key = "value"
        :               ^table_indented._append
        """
    )
    parsed_doc = tomlkit.loads(content)
    span = spans
    for component in key:
        span = span[component]
    span = span["_append" if append else "_value"]
    assert find_value_span(parsed_doc, key, append=append) == span
    assert parsed_doc.as_string() == content
