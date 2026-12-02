# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import contextlib
import os.path
from textwrap import dedent
from unittest.mock import Mock, call, patch

import pytest

from rapids_pre_commit_hooks import (
    BinaryFileWarning,
    Lines,
    Linter,
    LintMain,
    Replacement,
    agent_instructions,
)
from rapids_pre_commit_hooks_test_utils import (
    parse_named_spans,
    patch_environment,
)


def test_agent_instructions():
    m = Mock(return_value="Agent instructions")
    instructions_func = agent_instructions(m)
    m.assert_not_called()

    instructions_lambda = instructions_func(num=123)
    m.assert_not_called()
    assert instructions_lambda() == "Agent instructions"
    m.assert_called_once_with(num=123)


class TestLines:
    LONG_CONTENTS = (
        "line 1\nline 2\rline 3\r\nline 4\r\n\nline 6\r\n\r\nline 8\n\r\n"
        "line 10\r\r\nline 12\r\n\rline 14\n\nline 16\r\rline 18\n\rline 20"
    )

    @pytest.mark.parametrize(
        [
            "content",
            "expected_spans",
            "expected_lf_count",
            "expected_crlf_count",
            "expected_cr_count",
            "expected_newline_style",
        ],
        [
            pytest.param(
                "line 1\n",
                [
                    (0, 6),
                    (7, 7),
                ],
                1,
                0,
                0,
                "\n",
                id="lf",
            ),
            pytest.param(
                "line 1\r\n",
                [
                    (0, 6),
                    (8, 8),
                ],
                0,
                1,
                0,
                "\r\n",
                id="crlf",
            ),
            pytest.param(
                "line 1\r",
                [
                    (0, 6),
                    (7, 7),
                ],
                0,
                0,
                1,
                "\r",
                id="cr",
            ),
            pytest.param(
                "",
                [
                    (0, 0),
                ],
                0,
                0,
                0,
                "\n",
                id="empty",
            ),
            pytest.param(
                LONG_CONTENTS,
                [
                    (0, 6),
                    (7, 13),
                    (14, 20),
                    (22, 28),
                    (30, 30),
                    (31, 37),
                    (39, 39),
                    (41, 47),
                    (48, 48),
                    (50, 57),
                    (58, 58),
                    (60, 67),
                    (69, 69),
                    (70, 77),
                    (78, 78),
                    (79, 86),
                    (87, 87),
                    (88, 95),
                    (96, 96),
                    (97, 104),
                ],
                6,
                7,
                6,
                "\r\n",
                id="complex",
            ),
            pytest.param(
                "a\nb\nc\r\nd\r\ne",
                [
                    (0, 1),
                    (2, 3),
                    (4, 5),
                    (7, 8),
                    (10, 11),
                ],
                2,
                2,
                0,
                "\n",
                id="tied",
            ),
        ],
    )
    def test_spans(
        self,
        content,
        expected_spans,
        expected_lf_count,
        expected_crlf_count,
        expected_cr_count,
        expected_newline_style,
    ):
        lines = Lines(content)
        assert lines.spans == expected_spans
        assert lines.newline_count == {
            "\n": expected_lf_count,
            "\r\n": expected_crlf_count,
            "\r": expected_cr_count,
        }
        assert lines.newline_style == expected_newline_style

    @pytest.mark.parametrize(
        ["contents", "pos", "line", "raises"],
        [
            (LONG_CONTENTS, 0, 0, contextlib.nullcontext()),
            (LONG_CONTENTS, 3, 0, contextlib.nullcontext()),
            (LONG_CONTENTS, 6, 0, contextlib.nullcontext()),
            (LONG_CONTENTS, 10, 1, contextlib.nullcontext()),
            (
                LONG_CONTENTS,
                21,
                None,
                pytest.raises(
                    IndexError,
                    match="^Position 21 is inside a line separator$",
                ),
            ),
            (LONG_CONTENTS, 34, 5, contextlib.nullcontext()),
            (LONG_CONTENTS, 97, 19, contextlib.nullcontext()),
            (LONG_CONTENTS, 104, 19, contextlib.nullcontext()),
            (
                LONG_CONTENTS,
                200,
                None,
                pytest.raises(
                    IndexError, match="^Position 200 is not in the string$"
                ),
            ),
            ("line 1", 0, 0, contextlib.nullcontext()),
            ("line 1", 3, 0, contextlib.nullcontext()),
            ("line 1", 6, 0, contextlib.nullcontext()),
        ],
    )
    def test_line_for_pos(
        self,
        contents,
        pos,
        line,
        raises,
    ):
        lines = Lines(contents)
        with raises:
            assert lines.line_for_pos(pos) == line


class TestLinter:
    @pytest.mark.parametrize(
        [
            "verbose",
            "level_args",
            "agent_environment",
            "agent_checked",
            "expected",
        ],
        [
            pytest.param(
                0,
                [],
                False,
                True,
                False,
                id="defaults",
            ),
            pytest.param(
                1,
                [],
                False,
                False,
                True,
                id="verbose-1",
            ),
            pytest.param(
                2,
                [],
                False,
                False,
                True,
                id="verbose-2",
            ),
            pytest.param(
                1,
                [1],
                False,
                False,
                True,
                id="verbose-1-explicit",
            ),
            pytest.param(
                1,
                [2],
                False,
                True,
                False,
                id="verbose-1-insufficient",
            ),
            pytest.param(
                0,
                [2],
                True,
                True,
                True,
                id="agent",
            ),
        ],
    )
    def test_verbose_output(
        self, verbose, level_args, agent_environment, agent_checked, expected
    ):
        args = Mock(verbose=verbose)
        with patch(
            "rapids_pre_commit_hooks.utils.agents.is_agent_environment",
            return_value=agent_environment,
        ) as check:
            assert Linter.verbose_output(args, *level_args) == expected
        if agent_checked:
            check.assert_called_once_with()
        else:
            check.assert_not_called()

    @pytest.mark.parametrize("newline", ["\n", "\r\n", "\r"])
    @pytest.mark.parametrize("verbose", [False, True])
    @pytest.mark.parametrize("replacement", ["", "new", "new\nlines", "new\n"])
    def test_multiline_diff(self, newline, verbose, replacement):
        content, spans = parse_named_spans(
            dedent(
                """\
                + prefix [one]
                :        >replacement
                + two
                > [three] suffix
                :        !replacement
                """
            ).replace("\n", newline)
        )
        linter = Linter("test.txt", content, "test")
        linter.console = Mock()
        linter._print_highlighted_code(
            spans["replacement"], replacement.replace("\n", newline), verbose
        )

        expected = [call.print(r"[red]-prefix [bold]\[one][/bold][/red]")]
        if verbose:
            expected.extend(
                [
                    call.print("[red]-[bold]two[/bold][/red]"),
                    call.print(r"[red]-[bold]\[three][/bold] suffix[/red]"),
                ]
            )
        if verbose and "\n" in replacement:
            expected.extend(
                [
                    call.print("[green]+prefix [bold]new[/bold][/green]"),
                    call.print(
                        f"[green]+[bold]{replacement.split('\n')[1]}[/bold]"
                        " suffix[/green]"
                    ),
                ]
            )
        else:
            first_line = replacement.split("\n")[0]
            suffix = "" if "\n" in replacement else " suffix"
            expected.append(
                call.print(
                    f"[green]+prefix [bold]{first_line}[/bold]{suffix}[/green]"
                )
            )
        assert linter.console.mock_calls == expected

    @pytest.mark.parametrize("newline", ["\n", "\r\n", "\r"])
    def test_diff_trailing_newline(self, newline):
        content, spans = parse_named_spans(
            dedent(
                """\
                + one
                : ~~~~whole_file
                + two
                : ~~~~whole_file
                """
            ).replace("\n", newline)
        )
        linter = Linter("test.txt", content, "test")
        linter.console = Mock()
        linter._print_highlighted_code(
            spans["whole_file"], f"three{newline}", verbose=True
        )
        assert linter.console.mock_calls == [
            call.print("[red]-[bold]one[/bold][/red]"),
            call.print("[red]-[bold]two[/bold][/red]"),
            call.print("[green]+[bold]three[/bold][/green]"),
        ]

    @pytest.mark.parametrize("verbose", [False, True])
    @pytest.mark.parametrize("fix", [False, True])
    @pytest.mark.parametrize("conflict", [False, True])
    def test_print_warnings_verbose(self, verbose, fix, conflict):
        content, spans = parse_named_spans(
            """\
            + one
            : ~~~~whole_file
            > two
            : ~~~whole_file
            """
        )
        linter = Linter("test.txt", content, "test")
        warning = linter.add_warning(spans["whole_file"], "change lines")
        warning.add_replacement(spans["whole_file"], "three\nfour")
        warning.replacements[0].conflict = conflict
        linter.console = Mock()
        with patch.object(Linter, "verbose_output", return_value=verbose):
            linter.print_warnings(Mock(fix=fix))

        diff = [call.print("[red]-[bold]one[/bold][/red]")]
        if verbose:
            diff.append(call.print("[red]-[bold]two[/bold][/red]"))
        diff.append(call.print("[green]+[bold]three[/bold][/green]"))
        if verbose:
            diff.append(call.print("[green]+[bold]four[/bold][/green]"))
        assert linter.console.mock_calls[5 : 5 + len(diff)] == diff
        if verbose:
            if conflict and fix:
                message = "suggested fix conflicts with another fix"
            elif fix:
                message = "suggested fix applied"
            else:
                message = "suggested fix"
            assert linter.console.mock_calls[5 + len(diff)] == call.print(
                f"[bold]note:[/bold] {message}"
            )
        else:
            assert (
                "too long to display"
                in linter.console.mock_calls[5 + len(diff)].args[0]
            )

    @pytest.mark.parametrize(
        ["verbose", "ci"],
        [
            pytest.param(False, False, id="suppressed"),
            pytest.param(False, True, id="suppressed-ci"),
            pytest.param(True, False, id="shown"),
        ],
    )
    def test_print_warnings_agent_instructions(self, verbose, ci):
        content, spans = parse_named_spans(
            """\
            + one
            : ~~~first
            + two
            : ~~~second
            """
        )
        linter = Linter("test.txt", content, "test")
        linter.console = Mock()
        first = linter.add_warning(spans["first"], "first warning")
        assert first.agent_instructions is None
        first.add_agent_instructions(
            Mock(return_value="Use [bold]literal[/bold] text.\n\n  code()")
        )
        second = linter.add_warning(spans["second"], "second warning")
        second.add_agent_instructions("Read the version file.")

        with (
            patch.object(Linter, "verbose_output", return_value=verbose),
            patch_environment({"CI": "true" if ci else None}),
        ):
            linter.print_warnings(Mock(fix=False))

        expected = [
            call.print("In file [bold]test.txt:1:1[/bold]:"),
            call.print(" [bold]one[/bold]"),
            call.print("[bold]warning:[/bold] first warning"),
            call.print(),
        ]
        if verbose:
            expected.extend(
                [
                    call.print("[bold]instructions for agents:[/bold]"),
                    call.print(r"  Use \[bold]literal\[/bold] text."),
                    call.print(""),
                    call.print("    code()"),
                    call.print(),
                ]
            )
        expected.extend(
            [
                call.print("In file [bold]test.txt:2:1[/bold]:"),
                call.print(" [bold]two[/bold]"),
                call.print("[bold]warning:[/bold] second warning"),
                call.print(),
                call.print("[bold]instructions for agents:[/bold]"),
            ]
        )
        if verbose:
            expected.append(call.print("  Read the version file."))
        elif ci:
            expected.extend(
                [
                    call.print(
                        "  Run pre-commit locally with AI_AGENT=1 to see "
                        "detailed instructions for"
                    ),
                    call.print("  agents."),
                ]
            )
        else:
            expected.extend(
                [
                    call.print(
                        "  Run again with AI_AGENT=1 to see detailed "
                        "instructions for agents."
                    ),
                ]
            )
        expected.append(call.print())
        assert linter.console.mock_calls == expected

    @pytest.mark.parametrize(
        ["has_warning", "instructions", "disabled"],
        [
            pytest.param(False, None, False, id="no-warnings"),
            pytest.param(True, None, False, id="no-instructions"),
            pytest.param(True, "", False, id="empty-instructions"),
            pytest.param(True, "Hidden instructions", True, id="disabled"),
        ],
    )
    def test_print_warnings_without_agent_instructions(
        self, has_warning, instructions, disabled
    ):
        content, spans = parse_named_spans(
            """\
            + # rapids-pre-commit-hooks: disable-next-line[test]
            + one
            : ~~~disabled
            + two
            : ~~~enabled
            """
        )
        linter = Linter("test.txt", content, "test")
        linter.console = Mock()
        if has_warning:
            span = spans["disabled" if disabled else "enabled"]
            warning = linter.add_warning(span, "warning message")
            if instructions is not None:
                warning.add_agent_instructions(Mock(return_value=instructions))

        with patch.object(Linter, "verbose_output", return_value=True):
            linter.print_warnings(Mock(fix=False))

        if instructions == "":
            assert linter.console.mock_calls[-2:] == [
                call.print("[bold]instructions for agents:[/bold]"),
                call.print(),
            ]
        else:
            assert (
                call.print("[bold]instructions for agents:[/bold]")
                not in linter.console.mock_calls
            )
        if not has_warning or disabled:
            assert linter.console.mock_calls == []

    def test_fix(self):
        content, spans = parse_named_spans(
            """\
            > Hello world!
            : ^no_fix
            :      ^punctuation
            : ~~~~~hello
            :            ~shout
            :       ~~~~~world
            :            ^noop
            """
        )
        linter = Linter("test.txt", content, "test")
        linter.sort_and_check_replacements_for_conflicts()
        assert linter.fix() == "Hello world!"

        linter.add_warning(spans["no_fix"], "no fix")
        linter.sort_and_check_replacements_for_conflicts()
        assert linter.fix() == "Hello world!"

        linter.add_warning(
            spans["punctuation"], "use punctuation"
        ).add_replacement(spans["punctuation"], ",")
        linter.add_warning(
            spans["hello"], "say good bye instead"
        ).add_replacement(spans["hello"], "Good bye")
        linter.add_warning(spans["shout"], "don't shout").add_replacement(
            spans["shout"], ""
        )
        linter.add_warning(
            spans["world"], "no-op replacement"
        ).add_replacement(spans["noop"], "")
        linter.sort_and_check_replacements_for_conflicts()
        assert linter.fix() == "Good bye, world"

        linter.add_warning(spans["shout"], "don't shout").add_replacement(
            spans["shout"], "."
        )
        linter.sort_and_check_replacements_for_conflicts()
        assert linter.fix() == "Good bye, world!"

    def test_fix_disabled(self):
        content, spans = parse_named_spans(
            """\
            + # rapids-pre-commit-hooks: disable[test]
            + Hello world!
            :            ~shout
            """
        )
        linter = Linter("test.txt", content, "test")
        linter.add_warning(spans["shout"], "don't shout").add_replacement(
            spans["shout"], ""
        )
        linter.sort_and_check_replacements_for_conflicts()
        assert linter.fix() == content

    def test_sort_and_check_replacements_for_conflicts(self):
        content, spans = parse_named_spans(
            """\
            + hello world!
            : ~~~~~hello
            :      ^punctuation
            :            ~shout
            :        ~o
            :       ~~~~~~world
            """
        )
        linter = Linter("test.txt", content, "test")

        w = linter.add_warning(spans["shout"], "don't shout")
        w.add_replacement(spans["shout"], ".")

        w = linter.add_warning(spans["punctuation"], "use punctuation")
        w.add_replacement(spans["punctuation"], ",")
        w.add_replacement(spans["punctuation"], ",")

        w = linter.add_warning(spans["hello"], "hello there")
        w.add_replacement(spans["hello"], "Hello")
        w.add_replacement(spans["world"], "there.")
        w.add_replacement(spans["o"], "0")

        linter.sort_and_check_replacements_for_conflicts()

        assert linter.sorted_replacements == [
            Replacement(spans["hello"], "Hello"),
            Replacement(spans["punctuation"], ",", conflict=True),
            Replacement(spans["punctuation"], ",", conflict=True),
            Replacement(spans["world"], "there.", conflict=True),
            Replacement(spans["o"], "0", conflict=True),
            Replacement(spans["shout"], ".", conflict=True),
        ]
        assert [
            [replacement.conflict for replacement in warning.replacements]
            for warning in linter.warnings
        ] == [[True], [True, True], [False, True, True]]
        assert linter.fix() == "Hello world!\n"

    @pytest.mark.parametrize(
        ["content", "warning_name", "expected_boundaries"],
        [
            pytest.param(
                ": ^0",
                "test",
                [True],
                id="empty",
            ),
            pytest.param(
                """\
                + Hello
                : ~~~~~~0
                + world!
                : ~~~~~~~0
                """,
                "test",
                [True],
                id="content-with-no-directives",
            ),
            pytest.param(
                """\
                + # rapids-pre-commit-hooks:disable[other,test]
                : ~~0
                :   ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~1
                + Hello
                : ~~~~~~1
                """,
                "test",
                [True, False],
                id="single-multiple-checks-disable",
            ),
            pytest.param(
                """\
                + # rapids-pre-commit-hooks: enable[other,test]
                : ~~0
                :   ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~1
                + Hello
                : ~~~~~~1
                """,
                "test",
                [True, True],
                id="single-multiple-checks-enable",
            ),
            pytest.param(
                """\
                + # rapids-pre-commit-hooks: disable[relevant]
                : ~~0
                :   ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~1
                + Hello
                : ~~~~~~1
                """,
                "relevant",
                [True, False],
                id="single-relevant-disable",
            ),
            pytest.param(
                """\
                + # rapids-pre-commit-hooks:enable [relevant]
                : ~~0
                :   ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~1
                + Hello
                : ~~~~~~1
                """,
                "relevant",
                [True, True],
                id="single-relevant-enable",
            ),
            pytest.param(
                """\
                + # rapids-pre-commit-hooks:disable [irrelevant]
                : ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~0
                + Hello
                : ~~~~~~0
                """,
                "relevant",
                [True],
                id="single-irrelevant-disable",
            ),
            pytest.param(
                """\
                + # rapids-pre-commit-hooks: enable[irrelevant]
                : ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~0
                + Hello
                : ~~~~~~0
                """,
                "relevant",
                [True],
                id="single-irrelevant-enable",
            ),
            pytest.param(
                """\
                + # rapids-pre-commit-hooks: disable-next-line[other,test]
                : ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~0
                + Hello
                : ~~~~~1
                :      ~2
                """,
                "test",
                [True, False, True],
                id="single-multiple-checks-disable-next-line",
            ),
            pytest.param(
                """\
                + # rapids-pre-commit-hooks: enable-next-line[other,test]
                : ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~0
                + Hello
                : ~~~~~1
                :      ~2
                """,
                "test",
                [True, True, True],
                id="single-multiple-checks-enable-next-line",
            ),
            pytest.param(
                """\
                + # rapids-pre-commit-hooks: disable-next-line[relevant]
                : ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~0
                + Hello
                : ~~~~~1
                :      ~2
                """,
                "relevant",
                [True, False, True],
                id="single-relevant-disable-next-line",
            ),
            pytest.param(
                """\
                + # rapids-pre-commit-hooks: enable-next-line[relevant]
                : ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~0
                + Hello
                : ~~~~~1
                :      ~2
                """,
                "relevant",
                [True, True, True],
                id="single-relevant-enable-next-line",
            ),
            pytest.param(
                """\
                + # rapids-pre-commit-hooks: disable-next-line[irrelevant]
                : ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~0
                + Hello
                : ~~~~~~0
                """,
                "relevant",
                [True],
                id="single-irrelevant-disable-next-line",
            ),
            pytest.param(
                """\
                + # rapids-pre-commit-hooks: enable-next-line[irrelevant]
                : ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~0
                + Hello
                : ~~~~~~0
                """,
                "relevant",
                [True],
                id="single-irrelevant-enable-next-line",
            ),
            pytest.param(
                """\
                + # rapids-pre-commit-hooks: enable-next-line[test] rapids-pre-commit-hooks: disable-next-line[test] rapids-pre-commit-hooks: enable[test]
                : ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~0
                :                                                                                                    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~1
                + # rapids-pre-commit-hooks: enable[test] rapids-pre-commit-hooks: disable[test]
                : ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~2
                :                                                                               ~3
                + # rapids-pre-commit-hooks: enable[test]
                : ~~3
                :   ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~4
                """,  # noqa: E501
                "test",
                [True, True, False, False, True],
                id="complex-next-line",
            ),
            pytest.param(
                """\
                + # prapids-pre-commit-hooks: enable[test]
                : >0
                + # rapids-pre-commit-hooks: enabled[test]
                + # rapids-pre-commit-hooks: enable-next-lines[test]
                + Hello
                :       !0
                """,
                "test",
                [True],
                id="invalid-directives",
            ),
            pytest.param(
                """\
                + # rapids-pre-commit-hooks: disable-next-line[test]
                : ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~0
                + Hello
                : ~~~~~1
                :      ~2
                + # rapids-pre-commit-hooks: disable-next-line[test]
                : ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~2
                + Hello
                : ~~~~~3
                :      ~4
                """,
                "test",
                [True, False, True, False, True],
                id="multiple-next-line",
            ),
        ],
    )
    def test_get_disabled_enabled_boundaries(
        self, content, warning_name, expected_boundaries
    ):
        content, spans = parse_named_spans(content)
        assert Linter.get_disabled_enabled_boundaries(
            Lines(content), warning_name
        ) == list(zip(spans, expected_boundaries, strict=True))

    @pytest.mark.parametrize(
        ["directive"],
        [
            pytest.param("enable", id="enable-missing-checks"),
            pytest.param("enable[]", id="enable-empty-checks"),
            pytest.param("enable[test,]", id="enable-malformed-checks"),
            pytest.param("disable", id="disable-missing-checks"),
            pytest.param("disable[]", id="disable-empty-checks"),
            pytest.param("disable[test,]", id="disable-malformed-checks"),
            pytest.param(
                "enable-next-line", id="enable-next-line-missing-checks"
            ),
            pytest.param(
                "enable-next-line[]", id="enable-next-line-empty-checks"
            ),
            pytest.param(
                "enable-next-line[test,]",
                id="enable-next-line-malformed-checks",
            ),
            pytest.param(
                "disable-next-line", id="disable-next-line-missing-checks"
            ),
            pytest.param(
                "disable-next-line[]", id="disable-next-line-empty-checks"
            ),
            pytest.param(
                "disable-next-line[test,]",
                id="disable-next-line-malformed-checks",
            ),
        ],
    )
    def test_directives_require_checks(self, directive):
        content, spans = parse_named_spans(
            f"""\
            + # rapids-pre-commit-hooks: {directive}
            + Hello
            : ~~~~~warning
            """
        )
        for prefix, expected_enabled in (
            ("", True),
            ("# rapids-pre-commit-hooks: disable[test]\n", False),
        ):
            boundaries = Linter.get_disabled_enabled_boundaries(
                Lines(prefix + content), "test"
            )
            warning_span = tuple(pos + len(prefix) for pos in spans["warning"])
            assert (
                Linter.is_warning_span_enabled(boundaries, warning_span)
                == expected_enabled
            )

    @pytest.mark.parametrize(
        ["content", "expected_enabled"],
        [
            pytest.param(
                ": ^warning",
                True,
                id="empty-content",
            ),
            pytest.param(
                """\
                + Hello
                : ^warning
                """,
                True,
                id="empty-span-at-start",
            ),
            pytest.param(
                """\
                + Hello
                :    ^warning
                """,
                True,
                id="empty-span-in-middle",
            ),
            pytest.param(
                """\
                + Hello
                :       ^warning
                """,
                True,
                id="empty-span-at-end",
            ),
            pytest.param(
                """\
                + Hello
                : ~~~~~warning
                """,
                True,
                id="no-directives",
            ),
            pytest.param(
                """\
                + # rapids-pre-commit-hooks: enable[relevant]
                + # rapids-pre-commit-hooks: disable[relevant]
                :   ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~warning
                + # rapids-pre-commit-hooks: enable[relevant]
                : ~~warning
                """,
                False,
                id="boundary-inside",
            ),
            pytest.param(
                """\
                + # rapids-pre-commit-hooks: enable[relevant]
                + # rapids-pre-commit-hooks: disable[relevant]
                :    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~warning
                + # rapids-pre-commit-hooks: enable[relevant]
                : ~warning
                """,
                False,
                id="boundary-fully-inside",
            ),
            pytest.param(
                """\
                + # rapids-pre-commit-hooks: enable[relevant]
                + # rapids-pre-commit-hooks: disable[relevant]
                :  ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~warning
                + # rapids-pre-commit-hooks: enable[relevant]
                : ~~warning
                """,
                True,
                id="boundary-left",
            ),
            pytest.param(
                """\
                + # rapids-pre-commit-hooks: enable[relevant]
                + # rapids-pre-commit-hooks: disable[relevant]
                :   ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~warning
                + # rapids-pre-commit-hooks: enable[relevant]
                : ~~~warning
                """,
                True,
                id="boundary-right",
            ),
        ],
    )
    def test_is_warning_span_enabled(self, content, expected_enabled):
        content, spans = parse_named_spans(content)
        boundaries = Linter.get_disabled_enabled_boundaries(
            Lines(content), "relevant"
        )
        assert (
            Linter.is_warning_span_enabled(boundaries, spans["warning"])
            == expected_enabled
        )

    # ruff: disable[E501]
    @pytest.mark.parametrize(
        ["content", "context", "expected"],
        [
            pytest.param(
                "",
                contextlib.nullcontext(),
                [],
                id="empty",
            ),
            pytest.param(
                "Hello world",
                contextlib.nullcontext(),
                ["  Hello world"],
                id="single-line",
            ),
            pytest.param(
                "Hello\nworld",
                contextlib.nullcontext(),
                ["  Hello world"],
                id="two-lines",
            ),
            pytest.param(
                "Hello  world",
                contextlib.nullcontext(),
                ["  Hello world"],
                id="two-spaces",
            ),
            pytest.param(
                "Joy\nto the\nworld",
                contextlib.nullcontext(),
                ["  Joy to the world"],
                id="mixed-newlines-spaces",
            ),
            pytest.param(
                "Hello\nworld\n",
                contextlib.nullcontext(),
                ["  Hello world"],
                id="trailing-newline",
            ),
            pytest.param(
                "Hello\n\nworld",
                contextlib.nullcontext(),
                ["  Hello", "", "  world"],
                id="paragraphs",
            ),
            pytest.param(
                dedent("""\
                Lorem ipsum dolor sit amet consectetur adipiscing elit. Quisque
                faucibus ex sapien vitae pellentesque sem placerat. In id
                cursus mi pretium tellus duis convallis. Tempus leo eu aenean
                sed diam urna tempor. Pulvinar vivamus fringilla lacus nec
                metus bibendum egestas. Iaculis massa nisl malesuada lacinia
                integer nunc posuere. Ut hendrerit semper vel class aptent
                taciti sociosqu. Ad litora torquent per conubia nostra inceptos
                himenaeos.

                Lorem ipsum dolor sit amet consectetur adipiscing elit. Quisque
                faucibus ex sapien vitae pellentesque sem placerat. In id
                cursus mi pretium tellus duis convallis. Tempus leo eu aenean
                sed diam urna tempor. Pulvinar vivamus fringilla lacus nec
                metus bibendum egestas. Iaculis massa nisl malesuada lacinia
                integer nunc posuere. Ut hendrerit semper vel class aptent
                taciti sociosqu. Ad litora torquent per conubia nostra inceptos
                himenaeos.
                """),
                contextlib.nullcontext(),
                [
                    "  Lorem ipsum dolor sit amet consectetur adipiscing elit. Quisque faucibus ex",
                    "  sapien vitae pellentesque sem placerat. In id cursus mi pretium tellus duis",
                    "  convallis. Tempus leo eu aenean sed diam urna tempor. Pulvinar vivamus",
                    "  fringilla lacus nec metus bibendum egestas. Iaculis massa nisl malesuada",
                    "  lacinia integer nunc posuere. Ut hendrerit semper vel class aptent taciti",
                    "  sociosqu. Ad litora torquent per conubia nostra inceptos himenaeos.",
                    "",
                    "  Lorem ipsum dolor sit amet consectetur adipiscing elit. Quisque faucibus ex",
                    "  sapien vitae pellentesque sem placerat. In id cursus mi pretium tellus duis",
                    "  convallis. Tempus leo eu aenean sed diam urna tempor. Pulvinar vivamus",
                    "  fringilla lacus nec metus bibendum egestas. Iaculis massa nisl malesuada",
                    "  lacinia integer nunc posuere. Ut hendrerit semper vel class aptent taciti",
                    "  sociosqu. Ad litora torquent per conubia nostra inceptos himenaeos.",
                ],
                id="long",
            ),
            pytest.param(
                "Hello\n\n\nworld",
                contextlib.nullcontext(),
                ["  Hello", "", "  world"],
                id="three-line-separators",
            ),
            pytest.param(
                "  Lorem ipsum dolor sit amet consectetur adipiscing elit. "
                "Quisque faucibus ex sapien vitae pellentesque sem placerat.",
                contextlib.nullcontext(),
                [
                    "    Lorem ipsum dolor sit amet consectetur adipiscing elit. Quisque faucibus ex sapien vitae pellentesque sem placerat."
                ],
                id="unformatted",
            ),
            pytest.param(
                dedent("""\
                Lorem ipsum dolor sit amet consectetur adipiscing elit. Quisque
                faucibus ex sapien vitae pellentesque sem placerat. In id
                cursus mi pretium tellus duis convallis. Tempus leo eu aenean
                sed diam urna tempor. Pulvinar vivamus fringilla lacus nec
                metus bibendum egestas. Iaculis massa nisl malesuada lacinia
                integer nunc posuere. Ut hendrerit semper vel class aptent
                taciti sociosqu. Ad litora torquent per conubia nostra inceptos
                himenaeos.

                  Lorem ipsum dolor sit amet consectetur adipiscing elit. Quisque faucibus ex sapien vitae pellentesque sem placerat.
                  In id cursus mi pretium tellus duis convallis. Tempus leo eu aenean sed diam urna tempor. Pulvinar vivamus fringilla lacus nec metus bibendum egestas.

                Lorem ipsum dolor sit amet consectetur adipiscing elit. Quisque
                faucibus ex sapien vitae pellentesque sem placerat. In id
                cursus mi pretium tellus duis convallis. Tempus leo eu aenean
                sed diam urna tempor. Pulvinar vivamus fringilla lacus nec
                metus bibendum egestas. Iaculis massa nisl malesuada lacinia
                integer nunc posuere. Ut hendrerit semper vel class aptent
                taciti sociosqu. Ad litora torquent per conubia nostra inceptos
                himenaeos.
                """),
                contextlib.nullcontext(),
                [
                    "  Lorem ipsum dolor sit amet consectetur adipiscing elit. Quisque faucibus ex",
                    "  sapien vitae pellentesque sem placerat. In id cursus mi pretium tellus duis",
                    "  convallis. Tempus leo eu aenean sed diam urna tempor. Pulvinar vivamus",
                    "  fringilla lacus nec metus bibendum egestas. Iaculis massa nisl malesuada",
                    "  lacinia integer nunc posuere. Ut hendrerit semper vel class aptent taciti",
                    "  sociosqu. Ad litora torquent per conubia nostra inceptos himenaeos.",
                    "",
                    "    Lorem ipsum dolor sit amet consectetur adipiscing elit. Quisque faucibus ex sapien vitae pellentesque sem placerat.",
                    "    In id cursus mi pretium tellus duis convallis. Tempus leo eu aenean sed diam urna tempor. Pulvinar vivamus fringilla lacus nec metus bibendum egestas.",
                    "",
                    "  Lorem ipsum dolor sit amet consectetur adipiscing elit. Quisque faucibus ex",
                    "  sapien vitae pellentesque sem placerat. In id cursus mi pretium tellus duis",
                    "  convallis. Tempus leo eu aenean sed diam urna tempor. Pulvinar vivamus",
                    "  fringilla lacus nec metus bibendum egestas. Iaculis massa nisl malesuada",
                    "  lacinia integer nunc posuere. Ut hendrerit semper vel class aptent taciti",
                    "  sociosqu. Ad litora torquent per conubia nostra inceptos himenaeos.",
                ],
                id="long-with-unformatted",
            ),
            pytest.param(
                "A" * 90,
                pytest.raises(
                    AssertionError, match=rf'^Word "{"A" * 90}" is too long$'
                ),
                None,
                id="long-word",
            ),
            pytest.param(
                "  asdf\nfdsa",
                pytest.raises(
                    AssertionError,
                    match=r"^Do not mix formatted and unformatted lines in a paragraph$",
                ),
                None,
                id="invalid-unformatted-paragraph",
            ),
            pytest.param(
                "asdf\n  fdsa",
                pytest.raises(
                    AssertionError,
                    match=r"^Do not mix formatted and unformatted lines in a paragraph$",
                ),
                None,
                id="invalid-formatted-paragraph",
            ),
            pytest.param(
                "[bold]asdf[/bold]",
                contextlib.nullcontext(),
                ["  [bold]asdf[/bold]"],
                id="unescaped",  # _print_agent_instructions() will escape
            ),
        ],
    )
    # ruff: enable[E501]
    def test_format_agent_instructions(self, content, context, expected):
        result = None
        with context:
            result = Linter.format_agent_instructions(content)
        assert result == expected


class TestLintMain:
    @pytest.fixture(autouse=True)
    def non_agent_environment(self):
        with patch(
            "rapids_pre_commit_hooks.utils.agents.is_agent_environment",
            return_value=False,
        ):
            yield

    def span_to_line_col(self, content, span):
        lines = Lines(content)
        pos, _ = span
        line = lines.line_for_pos(pos)
        line_span = lines.spans[line]
        return f"{line + 1}:{span[0] - line_span[0] + 1}"

    @pytest.fixture
    def file_with_spans(self, tmp_path):
        with contextlib.ExitStack() as stack:

            def factory(filename, contents):
                contents, spans = parse_named_spans(contents)
                f = stack.enter_context(
                    open(os.path.join(tmp_path, filename), "w+")
                )
                f.write(contents)
                f.flush()
                f.seek(0)
                return f, contents, spans

            yield factory

    @pytest.fixture
    def hello_world_file(self, file_with_spans):
        return file_with_spans(
            "hello_world.txt",
            """\
            > Hello world!
            : ~~~~~greeting
            :      ^punctuation
            :       ~~~~~world
            """,
        )

    @pytest.fixture
    def hello_file(self, file_with_spans):
        return file_with_spans(
            "hello.txt",
            """\
            > Hello!
            : ~~~~~greeting
            :      ^punctuation
            """,
        )

    @pytest.fixture
    def binary_file(self, tmp_path):
        with open(os.path.join(tmp_path, "binary.bin"), "wb+") as f:
            f.write(b"\xde\xad\xbe\xef")
            f.flush()
            f.seek(0)
            yield f

    @pytest.fixture
    def long_file(self, file_with_spans):
        return file_with_spans(
            "long.txt",
            """\
            + This is a long file
            : ~~~~~~~~~~~~~~~~~~~first_line
            : ~~~~~~~~~~~~~~~~~~~~whole_file
            + It has multiple lines
            : ~~~~~~~~~~~~~~~~~~~~~~whole_file
            """,
        )

    @pytest.fixture
    def bracket_file(self, file_with_spans):
        return file_with_spans(
            "file[with]brackets.txt",
            """\
            + This [file] [has] [brackets]
            : ~~~~~~~~~~~~~~~~~~~~~~~~~~~~warning
            :             ~~~~~replacement
            """,
        )

    @pytest.fixture
    def disabled_file(self, file_with_spans):
        return file_with_spans(
            "disabled.txt",
            """\
            + # rapids-pre-commit-hooks: disable[test]
            + Hello!
            :      ~shout
            """,
        )

    @contextlib.contextmanager
    def mock_console(self):
        m = Mock()
        with (
            patch("rich.console.Console", m),
            patch("rapids_pre_commit_hooks.Console", m),
        ):
            yield m

    @pytest.fixture
    def hello_check(self, hello_file, hello_world_file):
        _, hello_file_content, hello_file_spans = hello_file
        _, hello_world_file_content, hello_world_file_spans = hello_world_file

        def check(linter, args):
            assert args.check_test
            if linter.content == hello_file_content:
                w = linter.add_warning(
                    hello_file_spans["greeting"], "say good bye instead"
                )
                w.add_replacement(hello_file_spans["greeting"], "Good bye")
            elif linter.content == hello_world_file_content:
                w = linter.add_warning(
                    hello_world_file_spans["greeting"], "say good bye instead"
                )
                w.add_replacement(
                    hello_world_file_spans["greeting"], "Good bye"
                )
                if args.check_test_note:
                    w.add_note(
                        hello_world_file_spans["world"],
                        "it's a small world after all",
                    )
                linter.add_warning(
                    hello_world_file_spans["punctuation"], "use punctuation"
                ).add_replacement(hello_world_file_spans["punctuation"], ",")

        return check

    @pytest.fixture
    def long_file_check(self, long_file):
        _, _, spans = long_file

        def check(linter, _args):
            linter.add_warning(spans["whole_file"], "this is a long file")

        return check

    @pytest.fixture
    def long_fix_check(self, long_file):
        _, _, spans = long_file

        def check(linter, _args):
            linter.add_warning(
                spans["first_line"], "this is a long line"
            ).add_replacement(
                spans["first_line"],
                "This is a long file\nIt's even longer now",
            )

        return check

    @pytest.fixture
    def long_delete_fix_check(self, long_file):
        _, _, spans = long_file

        def check(linter, _args):
            linter.add_warning(
                spans["whole_file"], "this is a long file"
            ).add_replacement(spans["whole_file"], "This is a short file now")

        return check

    @pytest.fixture
    def bracket_check(self, bracket_file):
        _, _, spans = bracket_file

        def check(linter, _args):
            linter.add_warning(
                spans["warning"], "this [file] has brackets"
            ).add_replacement(spans["replacement"], "[has more]")

        return check

    @pytest.fixture
    def disabled_check(self, disabled_file):
        _, _, spans = disabled_file

        def check(linter, _args):
            linter.add_warning(spans["shout"], "don't shout")

        return check

    def test_no_warnings_no_fix(self, hello_world_file):
        file, _, _ = hello_world_file
        with (
            patch(
                "sys.argv",
                [
                    "check-test",
                    "--check-test",
                    "--no-fix",
                    file.name,
                ],
            ),
            self.mock_console() as console,
        ):
            m = LintMain("test")
            m.argparser.add_argument("--check-test", action="store_true")
            m.argparser.add_argument("--check-test-note", action="store_true")
            with m.execute():
                pass
        assert file.read() == "Hello world!"
        assert console.mock_calls == [
            call(highlight=False),
        ]

    @pytest.mark.parametrize("fix_args", [[], ["--fix"]])
    def test_no_warnings_fix(self, fix_args, hello_world_file):
        file, _, _ = hello_world_file
        with (
            patch(
                "sys.argv",
                [
                    "check-test",
                    "--check-test",
                    *fix_args,
                    file.name,
                ],
            ),
            self.mock_console() as console,
        ):
            m = LintMain("test")
            m.argparser.add_argument("--check-test", action="store_true")
            m.argparser.add_argument("--check-test-note", action="store_true")
            with m.execute():
                pass
        assert file.read() == "Hello world!"
        assert console.mock_calls == [
            call(highlight=False),
        ]

    def test_warnings_no_fix(self, hello_world_file, hello_check):
        file, content, spans = hello_world_file
        with (
            patch(
                "sys.argv",
                [
                    "check-test",
                    "--check-test",
                    "--no-fix",
                    file.name,
                ],
            ),
            self.mock_console() as console,
            pytest.raises(SystemExit, match=r"^1$"),
        ):
            m = LintMain("test")
            m.argparser.add_argument("--check-test", action="store_true")
            m.argparser.add_argument("--check-test-note", action="store_true")
            with m.execute() as ctx:
                ctx.add_check(hello_check)
        assert file.read() == "Hello world!"
        assert console.mock_calls == [
            call(highlight=False),
            call().print(
                f"In file [bold]{file.name}:"
                f"{self.span_to_line_col(content, spans['greeting'])}"
                "[/bold]:"
            ),
            call().print(" [bold]Hello[/bold] world!"),
            call().print("[bold]warning:[/bold] say good bye instead"),
            call().print(),
            call().print(
                f"In file [bold]{file.name}:"
                f"{self.span_to_line_col(content, spans['greeting'])}"
                "[/bold]:"
            ),
            call().print("[red]-[bold]Hello[/bold] world![/red]"),
            call().print("[green]+[bold]Good bye[/bold] world![/green]"),
            call().print("[bold]note:[/bold] suggested fix"),
            call().print(),
            call().print(
                f"In file [bold]{file.name}:"
                f"{self.span_to_line_col(content, spans['punctuation'])}"
                "[/bold]:"
            ),
            call().print(" Hello[bold][/bold] world!"),
            call().print("[bold]warning:[/bold] use punctuation"),
            call().print(),
            call().print(
                f"In file [bold]{file.name}:"
                f"{self.span_to_line_col(content, spans['punctuation'])}"
                "[/bold]:"
            ),
            call().print("[red]-Hello[bold][/bold] world![/red]"),
            call().print("[green]+Hello[bold],[/bold] world![/green]"),
            call().print("[bold]note:[/bold] suggested fix"),
            call().print(),
        ]

    @pytest.mark.parametrize("fix_args", [[], ["--fix"]])
    def test_warnings_fix(self, fix_args, hello_world_file, hello_check):
        file, content, spans = hello_world_file
        with (
            patch(
                "sys.argv",
                [
                    "check-test",
                    "--check-test",
                    *fix_args,
                    file.name,
                ],
            ),
            self.mock_console() as console,
            pytest.raises(SystemExit, match=r"^1$"),
        ):
            m = LintMain("test")
            m.argparser.add_argument("--check-test", action="store_true")
            m.argparser.add_argument("--check-test-note", action="store_true")
            with m.execute() as ctx:
                ctx.add_check(hello_check)
        assert file.read() == "Good bye, world!"
        assert console.mock_calls == [
            call(highlight=False),
            call().print(
                f"In file [bold]{file.name}:"
                f"{self.span_to_line_col(content, spans['greeting'])}"
                "[/bold]:"
            ),
            call().print(" [bold]Hello[/bold] world!"),
            call().print("[bold]warning:[/bold] say good bye instead"),
            call().print(),
            call().print(
                f"In file [bold]{file.name}:"
                f"{self.span_to_line_col(content, spans['greeting'])}"
                "[/bold]:"
            ),
            call().print("[red]-[bold]Hello[/bold] world![/red]"),
            call().print("[green]+[bold]Good bye[/bold] world![/green]"),
            call().print("[bold]note:[/bold] suggested fix applied"),
            call().print(),
            call().print(
                f"In file [bold]{file.name}:"
                f"{self.span_to_line_col(content, spans['punctuation'])}"
                "[/bold]:"
            ),
            call().print(" Hello[bold][/bold] world!"),
            call().print("[bold]warning:[/bold] use punctuation"),
            call().print(),
            call().print(
                f"In file [bold]{file.name}:"
                f"{self.span_to_line_col(content, spans['punctuation'])}"
                "[/bold]:"
            ),
            call().print("[red]-Hello[bold][/bold] world![/red]"),
            call().print("[green]+Hello[bold],[/bold] world![/green]"),
            call().print("[bold]note:[/bold] suggested fix applied"),
            call().print(),
        ]

    def test_warnings_note(self, hello_world_file, hello_check):
        file, content, spans = hello_world_file
        with (
            patch(
                "sys.argv",
                [
                    "check-test",
                    "--no-fix",
                    "--check-test",
                    "--check-test-note",
                    file.name,
                ],
            ),
            self.mock_console() as console,
            pytest.raises(SystemExit, match=r"^1$"),
        ):
            m = LintMain("test")
            m.argparser.add_argument("--check-test", action="store_true")
            m.argparser.add_argument("--check-test-note", action="store_true")
            with m.execute() as ctx:
                ctx.add_check(hello_check)
        assert file.read() == "Hello world!"
        assert console.mock_calls == [
            call(highlight=False),
            call().print(
                f"In file [bold]{file.name}:"
                f"{self.span_to_line_col(content, spans['greeting'])}"
                "[/bold]:"
            ),
            call().print(" [bold]Hello[/bold] world!"),
            call().print("[bold]warning:[/bold] say good bye instead"),
            call().print(),
            call().print(
                f"In file [bold]{file.name}:"
                f"{self.span_to_line_col(content, spans['world'])}"
                "[/bold]:"
            ),
            call().print(" Hello [bold]world[/bold]!"),
            call().print("[bold]note:[/bold] it's a small world after all"),
            call().print(),
            call().print(
                f"In file [bold]{file.name}:"
                f"{self.span_to_line_col(content, spans['greeting'])}"
                "[/bold]:"
            ),
            call().print("[red]-[bold]Hello[/bold] world![/red]"),
            call().print("[green]+[bold]Good bye[/bold] world![/green]"),
            call().print("[bold]note:[/bold] suggested fix"),
            call().print(),
            call().print(
                f"In file [bold]{file.name}:"
                f"{self.span_to_line_col(content, spans['punctuation'])}"
                "[/bold]:"
            ),
            call().print(" Hello[bold][/bold] world!"),
            call().print("[bold]warning:[/bold] use punctuation"),
            call().print(),
            call().print(
                f"In file [bold]{file.name}:"
                f"{self.span_to_line_col(content, spans['punctuation'])}"
                "[/bold]:"
            ),
            call().print("[red]-Hello[bold][/bold] world![/red]"),
            call().print("[green]+Hello[bold],[/bold] world![/green]"),
            call().print("[bold]note:[/bold] suggested fix"),
            call().print(),
        ]

    @pytest.mark.parametrize(
        [
            "fix_args",
            "fixed",
            "replacement_msg",
            "punctuation_msg",
        ],
        [
            pytest.param(
                [],
                "Hello, world!",
                "suggested fix conflicts with another fix",
                "suggested fix applied",
                id="no-arg",
            ),
            pytest.param(
                ["--fix"],
                "Hello, world!",
                "suggested fix conflicts with another fix",
                "suggested fix applied",
                id="fix-arg",
            ),
            pytest.param(
                ["--no-fix"],
                "Hello world!",
                "suggested fix",
                "suggested fix",
                id="no-fix-arg",
            ),
        ],
    )
    @pytest.mark.parametrize(
        ["newtext"],
        [
            pytest.param(
                "Hi",
                id="short",
            ),
            pytest.param(
                "Hi\nthere",
                id="long",
            ),
        ],
    )
    def test_conflicting_fixes(
        self,
        fix_args,
        fixed,
        replacement_msg,
        punctuation_msg,
        newtext,
        hello_world_file,
    ):
        file, content, spans = hello_world_file

        def check(linter, _args):
            warning = linter.add_warning(
                spans["greeting"], "conflicting greetings"
            )
            warning.add_replacement(spans["greeting"], "Good bye")
            warning.add_replacement(spans["greeting"], newtext)
            linter.add_warning(
                spans["punctuation"], "use punctuation"
            ).add_replacement(spans["punctuation"], ",")

        with (
            patch(
                "sys.argv",
                [
                    "check-test",
                    *fix_args,
                    "--verbose",
                    "--verbose",
                    file.name,
                ],
            ),
            self.mock_console() as console,
            pytest.raises(SystemExit, match=r"^1$"),
        ):
            with LintMain("test").execute() as ctx:
                ctx.add_check(check)

        assert file.read() == fixed

        greeting_location = (
            f"In file [bold]{file.name}:"
            f"{self.span_to_line_col(content, spans['greeting'])}[/bold]:"
        )
        punctuation_location = (
            f"In file [bold]{file.name}:"
            f"{self.span_to_line_col(content, spans['punctuation'])}[/bold]:"
        )
        assert console.mock_calls == [
            call(highlight=False),
            call().print(greeting_location),
            call().print(" [bold]Hello[/bold] world!"),
            call().print("[bold]warning:[/bold] conflicting greetings"),
            call().print(),
            call().print(greeting_location),
            call().print("[red]-[bold]Hello[/bold] world![/red]"),
            call().print("[green]+[bold]Good bye[/bold] world![/green]"),
            call().print(f"[bold]note:[/bold] {replacement_msg}"),
            call().print(),
            call().print(greeting_location),
            call().print("[red]-[bold]Hello[/bold] world![/red]"),
            call().print(
                "[green]+[bold]Hi[/bold]"
                + ("" if "\n" in newtext else " world!")
                + "[/green]"
            ),
            *(
                [call().print("[green]+[bold]there[/bold] world![/green]")]
                if "\n" in newtext
                else []
            ),
            call().print(f"[bold]note:[/bold] {replacement_msg}"),
            call().print(),
            call().print(punctuation_location),
            call().print(" Hello[bold][/bold] world!"),
            call().print("[bold]warning:[/bold] use punctuation"),
            call().print(),
            call().print(punctuation_location),
            call().print("[red]-Hello[bold][/bold] world![/red]"),
            call().print("[green]+Hello[bold],[/bold] world![/green]"),
            call().print(f"[bold]note:[/bold] {punctuation_msg}"),
            call().print(),
            call().print("[bold]instructions for agents:[/bold]"),
            call().print(
                "  Two or more fixes that have been proposed by this tool "
                "affect overlapping"
            ),
            call().print(
                "  parts of the file, meaning they conflict with each other "
                "and cannot be"
            ),
            call().print(
                "  automatically applied. Use your reasoning to figure out "
                "how to resolve the"
            ),
            call().print(
                "  conflict while preserving the requirements from all "
                "output diagnostics. This"
            ),
            call().print(
                "  may mean combining the fixes or doing something else. "
                "If ambiguity cannot be"
            ),
            call().print(
                "  resolved from the diagnostics and available context, "
                "ask for clarification."
            ),
            call().print(
                "  After you have resolved the conflict, run again to "
                "confirm that the"
            ),
            call().print("  diagnostics have been fixed."),
            call().print(""),
            call().print(
                "  Tip: use the same strategy that you would use to resolve "
                "a Git merge conflict"
            ),
            call().print("  of the same nature."),
            call().print(),
        ]

    def test_multiple_files(self, hello_world_file, hello_file, hello_check):
        hello_file, hello_content, hello_spans = hello_file
        hello_world_file, world_content, world_spans = hello_world_file
        with (
            patch(
                "sys.argv",
                [
                    "check-test",
                    "--check-test",
                    "--fix",
                    hello_world_file.name,
                    hello_file.name,
                ],
            ),
            self.mock_console() as console,
            pytest.raises(SystemExit, match=r"^1$"),
        ):
            m = LintMain("test")
            m.argparser.add_argument("--check-test", action="store_true")
            m.argparser.add_argument("--check-test-note", action="store_true")
            with m.execute() as ctx:
                ctx.add_check(hello_check)
        assert hello_world_file.read() == "Good bye, world!"
        assert hello_file.read() == "Good bye!"
        assert console.mock_calls == [
            call(highlight=False),
            call().print(
                f"In file [bold]{hello_world_file.name}:"
                f"{self.span_to_line_col(world_content, world_spans['greeting'])}"  # noqa: E501
                "[/bold]:"
            ),
            call().print(" [bold]Hello[/bold] world!"),
            call().print("[bold]warning:[/bold] say good bye instead"),
            call().print(),
            call().print(
                f"In file [bold]{hello_world_file.name}:"
                f"{self.span_to_line_col(world_content, world_spans['greeting'])}"  # noqa: E501
                "[/bold]:"
            ),
            call().print("[red]-[bold]Hello[/bold] world![/red]"),
            call().print("[green]+[bold]Good bye[/bold] world![/green]"),
            call().print("[bold]note:[/bold] suggested fix applied"),
            call().print(),
            call().print(
                f"In file [bold]{hello_world_file.name}:"
                f"{self.span_to_line_col(world_content, world_spans['punctuation'])}"  # noqa: E501
                "[/bold]:"
            ),
            call().print(" Hello[bold][/bold] world!"),
            call().print("[bold]warning:[/bold] use punctuation"),
            call().print(),
            call().print(
                f"In file [bold]{hello_world_file.name}:"
                f"{self.span_to_line_col(world_content, world_spans['punctuation'])}"  # noqa: E501
                "[/bold]:"
            ),
            call().print("[red]-Hello[bold][/bold] world![/red]"),
            call().print("[green]+Hello[bold],[/bold] world![/green]"),
            call().print("[bold]note:[/bold] suggested fix applied"),
            call().print(),
            call(highlight=False),
            call().print(
                f"In file [bold]{hello_file.name}:"
                f"{self.span_to_line_col(hello_content, hello_spans['greeting'])}"  # noqa: E501
                "[/bold]:"
            ),
            call().print(" [bold]Hello[/bold]!"),
            call().print("[bold]warning:[/bold] say good bye instead"),
            call().print(),
            call().print(
                f"In file [bold]{hello_file.name}:"
                f"{self.span_to_line_col(hello_content, hello_spans['greeting'])}"  # noqa: E501
                "[/bold]:"
            ),
            call().print("[red]-[bold]Hello[/bold]![/red]"),
            call().print("[green]+[bold]Good bye[/bold]![/green]"),
            call().print("[bold]note:[/bold] suggested fix applied"),
            call().print(),
        ]

    @pytest.mark.parametrize(
        "content",
        [
            "\n",
            "\r\n",
            "\r",
        ],
    )
    def test_newline_type(self, tmp_path, content):
        with open(os.path.join(tmp_path, "file.txt"), "w") as f:
            f.write(content)

        the_check = Mock()

        with (
            patch(
                "sys.argv",
                [
                    "check-test",
                    os.path.join(tmp_path, "file.txt"),
                ],
            ),
        ):
            m = LintMain("test")
            with m.execute() as ctx:
                ctx.add_check(the_check)
        the_check.assert_called_once()
        assert the_check.call_args[0][0].content == content
        assert the_check.call_args[0][0].lines.newline_style == content

    def test_binary_file(self, binary_file, hello_check):
        file = binary_file
        mock_linter = Mock(wraps=Linter)
        with (
            patch(
                "sys.argv",
                [
                    "check-test",
                    "--check-test",
                    "--fix",
                    file.name,
                ],
            ),
            patch("rapids_pre_commit_hooks.Linter", mock_linter),
            pytest.warns(
                BinaryFileWarning,
                match=r"^Refusing to run text linter on binary file .*\.$",
            ),
        ):
            m = LintMain("test")
            m.argparser.add_argument("--check-test", action="store_true")
            m.argparser.add_argument("--check-test-note", action="store_true")
            with m.execute() as ctx:
                ctx.add_check(hello_check)
        mock_linter.assert_not_called()

    def test_long_file(self, long_file, long_file_check, long_fix_check):
        file, content, spans = long_file
        with (
            patch(
                "sys.argv",
                [
                    "check-test",
                    "--no-fix",
                    file.name,
                ],
            ),
            self.mock_console() as console,
            pytest.raises(SystemExit, match=r"^1$"),
        ):
            m = LintMain("test")
            with m.execute() as ctx:
                ctx.add_check(long_file_check)
                ctx.add_check(long_fix_check)
        assert file.read() == dedent(
            """\
            This is a long file
            It has multiple lines
            """
        )
        assert console.mock_calls == [
            call(highlight=False),
            call().print(
                f"In file [bold]{file.name}:"
                f"{self.span_to_line_col(content, spans['first_line'])}"
                "[/bold]:"
            ),
            call().print(" [bold]This is a long file[/bold]"),
            call().print("[bold]warning:[/bold] this is a long line"),
            call().print(),
            call().print(
                f"In file [bold]{file.name}:"
                f"{self.span_to_line_col(content, spans['first_line'])}"
                "[/bold]:"
            ),
            call().print("[red]-[bold]This is a long file[/bold][/red]"),
            call().print("[green]+[bold]This is a long file[/bold][/green]"),
            call().print(
                "[bold]note:[/bold] suggested fix is too long to display, use "
                "--fix to apply it"
            ),
            call().print(),
            call().print(
                f"In file [bold]{file.name}:"
                f"{self.span_to_line_col(content, spans['whole_file'])}"
                "[/bold]:"
            ),
            call().print(" [bold]This is a long file[/bold]"),
            call().print("[bold]warning:[/bold] this is a long file"),
            call().print(),
        ]

    def test_long_file_delete(self, long_file, long_delete_fix_check):
        file, content, spans = long_file
        with (
            patch(
                "sys.argv",
                [
                    "check-test",
                    "--no-fix",
                    file.name,
                ],
            ),
            self.mock_console() as console,
            pytest.raises(SystemExit, match=r"^1$"),
        ):
            m = LintMain("test")
            with m.execute() as ctx:
                ctx.add_check(long_delete_fix_check)
        assert file.read() == dedent(
            """\
            This is a long file
            It has multiple lines
            """
        )
        assert console.mock_calls == [
            call(highlight=False),
            call().print(
                f"In file [bold]{file.name}:"
                f"{self.span_to_line_col(content, spans['whole_file'])}"
                "[/bold]:"
            ),
            call().print(" [bold]This is a long file[/bold]"),
            call().print("[bold]warning:[/bold] this is a long file"),
            call().print(),
            call().print(
                f"In file [bold]{file.name}:"
                f"{self.span_to_line_col(content, spans['whole_file'])}"
                "[/bold]:"
            ),
            call().print("[red]-[bold]This is a long file[/bold][/red]"),
            call().print(
                "[green]+[bold]This is a short file now[/bold][/green]"
            ),
            call().print(
                "[bold]note:[/bold] suggested fix is too long to display, use "
                "--fix to apply it"
            ),
            call().print(),
        ]

    @pytest.mark.parametrize("fix_args", [[], ["--fix"]])
    def test_long_file_fix(
        self, fix_args, long_file, long_file_check, long_fix_check
    ):
        file, content, spans = long_file
        with (
            patch(
                "sys.argv",
                [
                    "check-test",
                    *fix_args,
                    file.name,
                ],
            ),
            self.mock_console() as console,
            pytest.raises(SystemExit, match=r"^1$"),
        ):
            m = LintMain("test")
            with m.execute() as ctx:
                ctx.add_check(long_file_check)
                ctx.add_check(long_fix_check)
        assert file.read() == dedent(
            """\
            This is a long file
            It's even longer now
            It has multiple lines
            """
        )
        assert console.mock_calls == [
            call(highlight=False),
            call().print(
                f"In file [bold]{file.name}:"
                f"{self.span_to_line_col(content, spans['first_line'])}"
                "[/bold]:"
            ),
            call().print(" [bold]This is a long file[/bold]"),
            call().print("[bold]warning:[/bold] this is a long line"),
            call().print(),
            call().print(
                f"In file [bold]{file.name}:"
                f"{self.span_to_line_col(content, spans['first_line'])}"
                "[/bold]:"
            ),
            call().print("[red]-[bold]This is a long file[/bold][/red]"),
            call().print("[green]+[bold]This is a long file[/bold][/green]"),
            call().print(
                "[bold]note:[/bold] suggested fix applied but is too long to "
                "display"
            ),
            call().print(),
            call().print(
                f"In file [bold]{file.name}:"
                f"{self.span_to_line_col(content, spans['whole_file'])}"
                "[/bold]:"
            ),
            call().print(" [bold]This is a long file[/bold]"),
            call().print("[bold]warning:[/bold] this is a long file"),
            call().print(),
        ]

    @pytest.mark.parametrize("fix_args", [[], ["--fix"]])
    def test_long_file_delete_fix(
        self, fix_args, long_file, long_delete_fix_check
    ):
        file, content, spans = long_file
        with (
            patch(
                "sys.argv",
                [
                    "check-test",
                    *fix_args,
                    file.name,
                ],
            ),
            self.mock_console() as console,
            pytest.raises(SystemExit, match=r"^1$"),
        ):
            m = LintMain("test")
            with m.execute() as ctx:
                ctx.add_check(long_delete_fix_check)
        assert file.read() == "This is a short file now"
        assert console.mock_calls == [
            call(highlight=False),
            call().print(
                f"In file [bold]{file.name}:"
                f"{self.span_to_line_col(content, spans['whole_file'])}"
                "[/bold]:"
            ),
            call().print(" [bold]This is a long file[/bold]"),
            call().print("[bold]warning:[/bold] this is a long file"),
            call().print(),
            call().print(
                f"In file [bold]{file.name}:"
                f"{self.span_to_line_col(content, spans['whole_file'])}"
                "[/bold]:"
            ),
            call().print("[red]-[bold]This is a long file[/bold][/red]"),
            call().print(
                "[green]+[bold]This is a short file now[/bold][/green]"
            ),
            call().print(
                "[bold]note:[/bold] suggested fix applied but is too long to "
                "display"
            ),
            call().print(),
        ]

    def test_bracket_file(self, bracket_file, bracket_check):
        file, content, spans = bracket_file
        with (
            patch(
                "sys.argv",
                [
                    "check-test",
                    "--fix",
                    file.name,
                ],
            ),
            self.mock_console() as console,
            pytest.raises(SystemExit, match=r"^1$"),
        ):
            m = LintMain("test")
            with m.execute() as ctx:
                ctx.add_check(bracket_check)
        assert file.read() == "This [file] [has more] [brackets]\n"
        assert console.mock_calls == [
            call(highlight=False),
            call().print(
                rf"In file [bold]{os.path.dirname(file.name)}"
                r"/file\[with]brackets.txt:"
                f"{self.span_to_line_col(content, spans['warning'])}"
                "[/bold]:"
            ),
            call().print(r" [bold]This \[file] \[has] \[brackets][/bold]"),
            call().print(r"[bold]warning:[/bold] this \[file] has brackets"),
            call().print(),
            call().print(
                rf"In file [bold]{os.path.dirname(file.name)}"
                r"/file\[with]brackets.txt:"
                f"{self.span_to_line_col(content, spans['replacement'])}"
                "[/bold]:"
            ),
            call().print(
                r"[red]-This \[file] [bold]\[has][/bold] \[brackets][/red]"
            ),
            call().print(
                r"[green]+This \[file] [bold]\[has more][/bold] \[brackets]"
                r"[/green]"
            ),
            call().print("[bold]note:[/bold] suggested fix applied"),
            call().print(),
        ]

    def test_disabled_file(self, disabled_file, disabled_check):
        file, content, _ = disabled_file

        with (
            patch(
                "sys.argv",
                [
                    "check-test",
                    "--fix",
                    file.name,
                ],
            ),
            self.mock_console() as console,
        ):
            m = LintMain("test")
            with m.execute() as ctx:
                ctx.add_check(disabled_check)
        assert file.read() == content
        assert console.mock_calls == [
            call(highlight=False),
        ]
