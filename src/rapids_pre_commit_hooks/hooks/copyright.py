# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import argparse
import contextlib
import dataclasses
import datetime
import functools
import itertools
import os
import re
import warnings
from textwrap import dedent
from typing import TYPE_CHECKING

import Levenshtein

from .. import Lines, Linter, LintMain

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Iterable
    from typing import Optional

    import git

    from .. import LintWarning, Span


SPDX_COPYRIGHT_RE: re.Pattern = re.compile(
    r"(?P<spdx_filecopyrighttext_tag>SPDX-FileCopyrightText: )?"
    r"(?P<full_copyright_text>"
    r"(?P<nvidia_copyright_text>Copyright *(?:\(c\))? *"
    r"(?P<years>(?P<first_year>\d{4})(-(?P<last_year>\d{4}))?),?"
    r" *NVIDIA C(?:ORPORATION|orporation))[^\r\n]*)"
    r"(?:(?:\n|\r\n|\r)[^\r\n]*"
    r"(?P<spdx_license_identifier_tag>SPDX-License-Identifier: )"
    r"(?P<spdx_license_identifier_text>[^\r\n]+))?"
)
C_STYLE_COMMENTS_RE: re.Pattern = re.compile(
    r"\.(?:c|cc|cjs|cpp|css|cu|cuh|cxx|go|groovy|h|hpp|hxx|i|js|java|jsx|mjs|rs|scss|ts|tsx)$"
)
CMAKE_FILENAME_RE: re.Pattern = re.compile(
    r"(?:\.cmake|(?:^|/)CMakeLists\.txt)$"
)

LONG_FORM_LICENSE_TEXT: dict[str, list[str]] = {
    "Apache-2.0": [
        dedent(
            """\
            Licensed under the Apache License, Version 2.0 (the "License");
            you may not use this file except in compliance with the License.
            You may obtain a copy of the License at

                http://www.apache.org/licenses/LICENSE-2.0

            Unless required by applicable law or agreed to in writing, software
            distributed under the License is distributed on an "AS IS" BASIS,
            WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
            See the License for the specific language governing permissions and
            limitations under the License."""  # noqa: E501
        ),
        dedent(
            """\
            Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except
            in compliance with the License. You may obtain a copy of the License at

            http://www.apache.org/licenses/LICENSE-2.0

            Unless required by applicable law or agreed to in writing, software distributed under the License
            is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express
            or implied. See the License for the specific language governing permissions and limitations under
            the License."""  # noqa: E501
        ),
        dedent(
            """\
            Licensed under the Apache License, Version 2.0 (the "License");
            you may not use this file except in compliance with the License.
            You may obtain a copy of the License at

                http://www.apache.org/licenses/LICENSE-2.0

            Unless required by applicable law or agreed to in writing, software distributed under the License
            is distributed on an "AS IS" BASIS,  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express
            or implied. See the License for the specific language governing permissions and limitations under
            the License."""  # noqa: E501
        ),
    ],
}


@dataclasses.dataclass
class CopyrightMatch:
    span: "Span"
    spdx_filecopyrighttext_tag_span: "Span | None"
    full_copyright_text_span: "Span"
    nvidia_copyright_text_span: "Span"
    years_span: "Span"
    first_year_span: "Span"
    last_year_span: "Span | None"
    spdx_license_identifier_tag_span: "Span | None"
    spdx_license_identifier_text_span: "Span | None"
    long_form_text_span: "Span | None" = None


class NoTargetBranchWarning(RuntimeWarning):
    pass


class ConflictingFilesWarning(RuntimeWarning):
    pass


def force_spdx(args: "argparse.Namespace") -> bool:
    return args.force_spdx or bool(
        int(os.getenv("RAPIDS_COPYRIGHT_FORCE_SPDX", default="0"))
    )


def spdx(args: "argparse.Namespace") -> bool:
    return args.spdx or force_spdx(args)


def match_copyright(
    lines: Lines, filename: str | os.PathLike[str], start: int = 0
) -> CopyrightMatch | None:
    if re_match := SPDX_COPYRIGHT_RE.search(lines.content, start):

        def optional_match(name: str) -> "Span | None":
            try:
                return (
                    span if (span := re_match.span(name)) != (-1, -1) else None
                )
            except IndexError:
                return None

        match = CopyrightMatch(
            span=re_match.span(),
            spdx_filecopyrighttext_tag_span=optional_match(
                "spdx_filecopyrighttext_tag"
            ),
            full_copyright_text_span=re_match.span("full_copyright_text"),
            nvidia_copyright_text_span=re_match.span("nvidia_copyright_text"),
            years_span=re_match.span("years"),
            first_year_span=re_match.span("first_year"),
            last_year_span=optional_match("last_year"),
            spdx_license_identifier_tag_span=optional_match(
                "spdx_license_identifier_tag"
            ),
            spdx_license_identifier_text_span=optional_match(
                "spdx_license_identifier_text"
            ),
        )

        try:
            license_identifier = re_match.group("spdx_license_identifier_text")
        except IndexError:
            license_identifier = None

        if span := find_long_form_text(
            lines,
            filename,
            license_identifier,
            (
                match.spdx_license_identifier_tag_span
                or match.spdx_filecopyrighttext_tag_span
                or match.full_copyright_text_span
            )[0],
        ):
            match.long_form_text_span = span
            match.span = (match.span[0], span[1])

        return match

    return None


def match_all_copyright(
    lines: Lines,
    filename: str | os.PathLike[str],
    boundaries: list[tuple["Span", bool]],
) -> "Generator[CopyrightMatch]":
    start = 0

    while match := match_copyright(lines, filename, start):
        if Linter.is_warning_span_enabled(boundaries, match.span):
            yield match
        start = match.span[1]


def get_first_year(content: str, match: CopyrightMatch) -> int:
    return int(content[slice(*match.first_year_span)])


def get_last_year(content: str, match: CopyrightMatch) -> int:
    return int(
        content[slice(*(match.last_year_span or match.first_year_span))]
    )


def compute_prefix(
    lines: Lines, filename: str | os.PathLike[str], pos: int
) -> str:
    line = lines.line_for_pos(pos)
    prefix = lines.content[lines.spans[line][0] : pos]
    if C_STYLE_COMMENTS_RE.search(str(filename)):
        prefix = prefix.replace("/*", " *")
    return prefix


def find_long_form_text(
    lines: Lines,
    filename: str | os.PathLike[str],
    identifier: str | None,
    pos: int,
) -> "Span | None":
    prefix = compute_prefix(lines, filename, pos)
    line = lines.line_for_pos(pos)
    rest_of_lines = lines.spans[line + 1 :]

    licenses: Iterable[list[str]] = LONG_FORM_LICENSE_TEXT.values()
    if identifier:
        try:
            licenses = [LONG_FORM_LICENSE_TEXT[identifier]]
        except KeyError:
            return None

    def license_levenshtein_distance(
        license_text: str,
    ) -> tuple["Span", int] | None:
        """Do a line-by-line Levenshtein comparison between the license and \
        the text.

        Using Levenshtein edit distance allows us to detect slight variations
        and typos on the license text. We have seen enough such variations
        throughout RAPIDS to make a smart comparison worthwhile. This will help
        not only for the initial migration to SPDX but for enforcing the
        no-long-form-text rule for future contributions.

        We do a line-by-line cumulative score to avoid weird mismatching issues
        when the license text doesn't start on the same line as the actual
        text.
        """
        license_lines = license_text.split("\n")
        if len(rest_of_lines) < len(license_lines):
            return None

        first_line: str | None = None
        actual_license_lines: list[str] = []
        score = 0
        for license_line, file_span in zip(license_lines, rest_of_lines):
            file_line = lines.content[slice(*file_span)]
            if first_line is None:
                first_line = file_line
            if not file_line.startswith(prefix) and not prefix.startswith(
                file_line
            ):
                return None
            actual_license_line = file_line[len(prefix) :]
            actual_license_lines.append(actual_license_line)
            score += Levenshtein.distance(license_line, actual_license_line)
            if score >= 0.05 * len(license_text):
                return None

        assert first_line is not None
        return (
            (
                lines.spans[line + 1][0] + min(len(prefix), len(first_line)),
                lines.spans[line + len(actual_license_lines)][1],
            ),
            score,
        )

    scores: itertools.chain[tuple["Span", int]] = itertools.chain(
        (
            score_tuple
            for license_texts in licenses
            for license_text in license_texts
            if (
                score_tuple := license_levenshtein_distance(
                    f"\n{license_text}"
                )
            )
            is not None
        ),
        (
            score_tuple
            for license_texts in licenses
            for license_text in license_texts
            if (score_tuple := license_levenshtein_distance(license_text))
            is not None
        ),
    )
    span, score = min(scores, key=lambda score: score[1], default=(None, None))
    if score is not None:
        return span

    return None


def strip_copyright(
    lines: Lines, copyright_matches: list[CopyrightMatch]
) -> list[str]:
    segments = []

    def append_segment(start: int, item: CopyrightMatch) -> int:
        segments.append(lines.content[start : item.span[0]])
        return item.span[1]

    start = functools.reduce(append_segment, copyright_matches, 0)
    segments.append(lines.content[start:])
    return segments


def get_canonical_copyright_notice(first_year: int, last_year: int) -> str:
    years = (
        f"{first_year}-{last_year}"
        if first_year < last_year
        else f"{last_year}"
    )
    return (
        f"Copyright (c) {years}, NVIDIA CORPORATION & AFFILIATES. All rights "
        "reserved."
    )


def has_cmake_format_off_comment(
    linter: "Linter", match: CopyrightMatch
) -> bool:
    previous_line = linter.lines.line_for_pos(match.span[0]) - 1
    return (
        previous_line >= 0
        and "cmake-format: off"
        in linter.content[slice(*linter.lines.spans[previous_line])]
    )


def has_cmake_format_on_comment(
    linter: "Linter", match: CopyrightMatch
) -> bool:
    next_line = linter.lines.line_for_pos(match.span[1]) + 1
    return (
        next_line < len(linter.lines.spans)
        and "cmake-format: on"
        in linter.content[slice(*linter.lines.spans[next_line])]
    )


def add_copy_rename_note(
    linter: "Linter",
    warning: "LintWarning",
    change_type: str,
    old_filename: str | os.PathLike[str] | None,
) -> None:
    CHANGE_VERBS = {
        "C": "copied",
        "R": "renamed",
    }
    try:
        change_verb = CHANGE_VERBS[change_type]
    except KeyError:
        pass
    else:
        warning.add_note(
            (0, len(linter.content)),
            f"file was {change_verb} from '{old_filename}' and is assumed to "
            "share history with it",
        )
        warning.add_note(
            (0, len(linter.content)),
            "change file contents if you want its copyright dates to only be "
            "determined by its own edit history",
        )


def apply_copyright_revert(
    linter: "Linter",
    change_type: str,
    old_filename: str | os.PathLike[str] | None,
    old_content: str,
    old_match: CopyrightMatch,
    new_match: CopyrightMatch,
) -> None:
    if (
        old_content[slice(*old_match.years_span)]
        == linter.content[slice(*new_match.years_span)]
    ):
        warning_span = new_match.full_copyright_text_span
    else:
        warning_span = new_match.years_span
    w = linter.add_warning(
        warning_span,
        "copyright is not out of date and should not be updated",
    )
    w.add_replacement(
        new_match.full_copyright_text_span,
        get_canonical_copyright_notice(
            get_first_year(old_content, old_match),
            get_last_year(old_content, old_match),
        ),
    )
    add_copy_rename_note(linter, w, change_type, old_filename)


def apply_copyright_update(
    linter: "Linter",
    match: CopyrightMatch,
    year: int,
    warning_span: "Span",
    msg: str,
) -> None:
    w = linter.add_warning(warning_span, msg)
    w.add_replacement(
        match.full_copyright_text_span,
        get_canonical_copyright_notice(
            get_first_year(linter.content, match), year
        ),
    )


def apply_spdx_filecopyrighttext_tag_insert(
    linter: "Linter", match: CopyrightMatch, cmake: bool
) -> None:
    span = (
        match.full_copyright_text_span[0],
        match.full_copyright_text_span[0],
    )

    add_cmake_format_off = False
    if cmake:
        add_cmake_format_off = not has_cmake_format_off_comment(linter, match)

    w = linter.add_warning(
        match.full_copyright_text_span, "include SPDX-FileCopyrightText header"
    )
    w.add_replacement(
        span,
        (
            (
                f"cmake-format: off{linter.lines.newline_style}"
                + compute_prefix(
                    linter.lines,
                    linter.filename,
                    match.full_copyright_text_span[0],
                )
            )
            if add_cmake_format_off
            else ""
        )
        + "SPDX-FileCopyrightText: ",
    )
    if add_cmake_format_off:
        w.add_note(
            linter.lines.spans[
                linter.lines.line_for_pos(match.full_copyright_text_span[0])
            ],
            "no cmake-format: off comment before copyright notice",
        )


def apply_spdx_license_update(
    linter: "Linter", match: CopyrightMatch, identifier: str
) -> None:
    assert match.spdx_license_identifier_tag_span
    assert match.spdx_license_identifier_text_span
    w = linter.add_warning(
        (
            match.spdx_license_identifier_tag_span[0],
            match.spdx_license_identifier_text_span[1],
        ),
        "SPDX-License-Identifier is incorrect",
    )
    w.add_replacement(match.spdx_license_identifier_text_span, identifier)


def apply_spdx_license_insert(
    linter: "Linter", match: CopyrightMatch, identifier: str, cmake: bool
) -> None:
    match_start_pos = (
        match.spdx_filecopyrighttext_tag_span or match.full_copyright_text_span
    )[0]
    line = linter.lines.line_for_pos(match_start_pos)

    prefix = compute_prefix(linter.lines, linter.filename, match_start_pos)

    add_cmake_format_on = False
    if cmake and not match.long_form_text_span:
        add_cmake_format_on = not has_cmake_format_on_comment(linter, match)

    next_line_start_pos = linter.lines.spans[line][1]
    w = linter.add_warning(
        (match_start_pos, match.full_copyright_text_span[1]),
        "no SPDX-License-Identifier header found",
    )
    w.add_replacement(
        (next_line_start_pos, next_line_start_pos),
        f"{linter.lines.newline_style}{prefix}SPDX-License-Identifier: "
        f"{identifier}"
        f"""{
            f"{linter.lines.newline_style}{prefix}cmake-format: on"
            if add_cmake_format_on
            else ""
        }""",
    )
    if add_cmake_format_on:
        w.add_note(
            linter.lines.spans[line],
            "no cmake-format: on comment after copyright notice",
        )


def apply_spdx_long_form_text_removal(
    linter: "Linter", match: CopyrightMatch, cmake: bool
) -> None:
    assert match.long_form_text_span
    span = (
        (
            match.spdx_license_identifier_text_span
            or match.full_copyright_text_span
        )[1],
        match.long_form_text_span[1],
    )

    add_cmake_format_on = False
    if cmake:
        add_cmake_format_on = not has_cmake_format_on_comment(linter, match)

    w = linter.add_warning(
        match.long_form_text_span, "remove long-form copyright text"
    )
    w.add_replacement(
        span, "\n# cmake-format: on" if add_cmake_format_on else ""
    )
    if add_cmake_format_on:
        w.add_note(
            match.long_form_text_span,
            "no cmake-format: on comment after copyright notice",
        )


def apply_cmake_format_off_insert(
    linter: "Linter", match: CopyrightMatch
) -> None:
    line_span = linter.lines.spans[linter.lines.line_for_pos(match.span[0])]
    w = linter.add_warning(
        line_span, "no cmake-format: off comment before copyright notice"
    )
    w.add_replacement(
        (line_span[0], line_span[0]),
        f"# cmake-format: off{linter.lines.newline_style}",
    )


def apply_cmake_format_on_insert(
    linter: "Linter", match: CopyrightMatch
) -> None:
    line_span = linter.lines.spans[linter.lines.line_for_pos(match.span[1])]
    w = linter.add_warning(
        line_span, "no cmake-format: on comment after copyright notice"
    )
    w.add_replacement(
        (line_span[1], line_span[1]),
        f"{linter.lines.newline_style}# cmake-format: on",
    )


def apply_spdx_updates(
    linter: "Linter", args: "argparse.Namespace", match: CopyrightMatch
) -> None:
    cmake = bool(CMAKE_FILENAME_RE.search(linter.filename))

    if not match.spdx_filecopyrighttext_tag_span:
        apply_spdx_filecopyrighttext_tag_insert(linter, match, cmake)
    elif cmake:
        if not has_cmake_format_off_comment(linter, match):
            apply_cmake_format_off_insert(linter, match)

    if not match.spdx_license_identifier_text_span:
        apply_spdx_license_insert(
            linter, match, args.spdx_license_identifier, cmake
        )
    else:
        if (
            cmake
            and not match.long_form_text_span
            and not has_cmake_format_on_comment(linter, match)
        ):
            apply_cmake_format_on_insert(linter, match)
        if (
            linter.content[slice(*match.spdx_license_identifier_text_span)]
            != args.spdx_license_identifier
        ):
            apply_spdx_license_update(
                linter, match, args.spdx_license_identifier
            )

    if match.long_form_text_span:
        apply_spdx_long_form_text_removal(linter, match, cmake)


def apply_copyright_insert(
    repo: "git.Repo | None", linter: "Linter", args: "argparse.Namespace"
) -> None:
    last_year = datetime.date.today().year
    first_year = last_year
    if repo:
        log_commits = repo.git.log(
            "--format=format:%H",
            "--reverse",
            "-z",
            "--find-copies",
            "--find-copies-harder",
            "--",
            linter.filename,
        ).split("\0")
        first_commit = log_commits[0]
        if first_commit:
            first_year = datetime.datetime.fromtimestamp(
                repo.commit(first_commit).authored_date
            ).year

    if spdx(args):
        lines = [
            "SPDX-FileCopyrightText: "
            f"{get_canonical_copyright_notice(first_year, last_year)}",
            f"SPDX-License-Identifier: {args.spdx_license_identifier}",
        ]
    else:
        lines = [
            get_canonical_copyright_notice(first_year, last_year),
        ]
    if CMAKE_FILENAME_RE.search(linter.filename):
        lines = [
            "cmake-format: off",
            *lines,
            "cmake-format: on",
        ]

    pos = 0
    if linter.content.startswith("#!"):
        pos = linter.lines.spans[1][0]

    extra_newline = (
        ""
        if pos >= len(linter.content) or linter.content[pos] in "\r\n"
        else linter.lines.newline_style
    )

    if C_STYLE_COMMENTS_RE.search(linter.filename):
        lines_str = f"{linter.lines.newline_style} * ".join(lines)
        content = (
            f"/*{linter.lines.newline_style} * {lines_str}"
            f"{linter.lines.newline_style} */"
            f"{linter.lines.newline_style}{extra_newline}"
        )
    elif linter.filename.endswith(".bat"):
        lines_str = f"{linter.lines.newline_style}REM ".join(lines)
        content = f"REM {lines_str}{linter.lines.newline_style}{extra_newline}"
    elif linter.filename.endswith(".xml"):
        lines_str = linter.lines.newline_style.join(lines)
        content = (
            f"<!--{linter.lines.newline_style}{lines_str}"
            f"{linter.lines.newline_style}-->"
            f"{linter.lines.newline_style}{extra_newline}"
        )
    else:
        lines_str = f"{linter.lines.newline_style}# ".join(lines)
        content = f"# {lines_str}{linter.lines.newline_style}{extra_newline}"

    w = linter.add_warning((0, 0), "no copyright notice found")
    w.add_replacement((pos, pos), content)


def apply_copyright_check(
    repo: "git.Repo | None",
    linter: "Linter",
    args: "argparse.Namespace",
    change_type: str,
    old_filename: str | os.PathLike[str] | None,
    old_content: str | None,
) -> None:
    content_changed = linter.content != old_content

    if content_changed or force_spdx(args):
        year_env = os.getenv("RAPIDS_TEST_YEAR")
        if year_env:
            try:
                current_year = int(year_env)
            except ValueError:
                current_year = datetime.datetime.now().year
        else:
            current_year = datetime.datetime.now().year
        new_copyright_matches = list(
            match_all_copyright(
                linter.lines,
                linter.filename,
                linter.disabled_enabled_boundaries,
            )
        )

        if old_content is not None:
            assert old_filename is not None
            old_lines = Lines(old_content)
            old_copyright_matches = list(
                match_all_copyright(
                    old_lines,
                    old_filename,
                    Linter.get_disabled_enabled_boundaries(
                        old_lines, "verify-copyright"
                    ),
                )
            )

        def match_year_sort(
            match: CopyrightMatch,
        ) -> tuple[int, int]:  # not a Span
            return (
                get_last_year(linter.content, match),
                get_first_year(linter.content, match),
            )

        if old_content is not None and strip_copyright(
            old_lines, old_copyright_matches
        ) == strip_copyright(linter.lines, new_copyright_matches):
            if content_changed:
                for old_match, new_match in zip(
                    old_copyright_matches, new_copyright_matches
                ):
                    if (
                        get_first_year(old_content, old_match),
                        get_last_year(old_content, old_match),
                    ) != (
                        get_first_year(linter.content, new_match),
                        get_last_year(linter.content, new_match),
                    ):
                        apply_copyright_revert(
                            linter,
                            change_type,
                            old_filename,
                            old_content,
                            old_match,
                            new_match,
                        )
                    elif old_content[
                        slice(*old_match.full_copyright_text_span)
                    ] != linter.content[
                        slice(*new_match.full_copyright_text_span)
                    ] and linter.content[
                        slice(*new_match.full_copyright_text_span)
                    ] != get_canonical_copyright_notice(
                        get_first_year(linter.content, new_match),
                        get_last_year(linter.content, new_match),
                    ):
                        apply_copyright_update(
                            linter,
                            new_match,
                            get_last_year(linter.content, new_match),
                            new_match.full_copyright_text_span,
                            "copyright notice does not match canonical notice",
                        )

            if force_spdx(args):
                if new_copyright_matches:
                    newest_match = max(
                        new_copyright_matches, key=match_year_sort
                    )
                    apply_spdx_updates(linter, args, newest_match)
                else:
                    apply_copyright_insert(repo, linter, args)
        elif new_copyright_matches:
            newest_match = max(new_copyright_matches, key=match_year_sort)
            if get_last_year(linter.content, newest_match) < current_year:
                apply_copyright_update(
                    linter,
                    newest_match,
                    current_year,
                    newest_match.years_span,
                    "copyright is out of date",
                )
            elif linter.content[
                slice(*newest_match.full_copyright_text_span)
            ] != get_canonical_copyright_notice(
                get_first_year(linter.content, newest_match),
                get_last_year(linter.content, newest_match),
            ):
                apply_copyright_update(
                    linter,
                    newest_match,
                    get_last_year(linter.content, newest_match),
                    newest_match.full_copyright_text_span,
                    "copyright notice does not match canonical notice",
                )
            if spdx(args):
                apply_spdx_updates(linter, args, newest_match)
        else:
            apply_copyright_insert(repo, linter, args)


def get_target_branch(repo: "git.Repo", args: "argparse.Namespace") -> str:
    """Determine which branch is the "target" branch.

    The target branch is determined in the following order:

    * If the ``--target-branch`` argument is passed, that branch is used. This
      allows users to set a base branch on the command line.
    * If the ``$TARGET_BRANCH`` environment variable is defined, that branch is
      used. This allows users to locally set a base branch on a one-time basis.
    * If the ``$GITHUB_BASE_REF`` environment variable is defined, that branch
      is used. This allows GitHub Actions to easily use this tool.
    * If the ``$RAPIDS_BASE_BRANCH`` environment variable is defined, that
      branch is used. This allows GitHub Actions inside ``copy-pr-bot`` to
      easily use this tool.
    * If the Git configuration option ``rapidsai.baseBranch`` is defined, that
      branch is used. This allows users to locally set a base branch on a
      long-term basis.
    * If the ``--main-branch`` argument is passed, that branch is used. If no
      ``--main-branch`` argument is explicitly passed, ``main`` is used by
      default.
    """
    # Try --target-branch
    if args.target_branch:
        return args.target_branch

    # Try environment
    if target_branch_name := os.getenv("TARGET_BRANCH"):
        return target_branch_name
    if target_branch_name := os.getenv("GITHUB_BASE_REF"):
        return target_branch_name
    if target_branch_name := os.getenv("RAPIDS_BASE_BRANCH"):
        return target_branch_name

    # Try config
    with repo.config_reader() as r:
        target_branch_name = r.get("rapidsai", "baseBranch", fallback=None)
    if target_branch_name:
        return target_branch_name

    # Default to --main-branch
    return args.main_branch


def get_target_branch_upstream_commit(
    repo: "git.Repo", args: "argparse.Namespace"
) -> "Optional[git.Commit]":
    # If no target branch can be determined, use HEAD if it exists
    target_branch_name = get_target_branch(repo, args)
    if target_branch_name is None:
        try:
            return repo.head.commit
        except ValueError:
            return None

    commits_to_try = []

    try:
        target_branch = repo.heads[target_branch_name]
    except IndexError:
        pass
    else:
        # Try the branch specified by the branch name
        commits_to_try.append(target_branch.commit)

        # If the branch has an upstream, try it and exit
        if target_branch_upstream := target_branch.tracking_branch():
            return max(
                [target_branch.commit, target_branch_upstream.commit],
                key=lambda commit: commit.committed_datetime,
            )

    def try_get_ref(remote: "git.Remote") -> "Optional[git.Reference]":
        try:
            return remote.refs[target_branch_name]
        except IndexError:
            return None

    try:
        # Try branches in all remotes that have the branch name
        upstream_commit = max(
            (
                upstream
                for remote in repo.remotes
                if (upstream := try_get_ref(remote))
            ),
            key=lambda upstream: upstream.commit.committed_datetime,
        ).commit
    except ValueError:
        pass
    else:
        commits_to_try.append(upstream_commit)

    if commits_to_try:
        return max(
            commits_to_try, key=lambda commit: commit.committed_datetime
        )

    # No branch with the specified name, local or remote, can be found, so
    # return HEAD if it exists
    try:
        return repo.head.commit
    except ValueError:
        return None


def get_changed_files(
    repo: "git.Repo | None",
    args: "argparse.Namespace",
) -> "dict[str | os.PathLike[str], tuple[str, Optional[git.Blob]]]":
    if not repo:
        return {
            os.path.relpath(os.path.join(dirpath, filename), "."): ("A", None)
            for dirpath, dirnames, filenames in os.walk(".")
            for filename in filenames
        }

    changed_files: dict[
        str | os.PathLike[str], tuple[str, Optional["git.Blob"]]
    ] = {f: ("A", None) for f in repo.untracked_files}
    target_branch_upstream_commit = get_target_branch_upstream_commit(
        repo, args
    )
    if target_branch_upstream_commit is None:
        changed_files.update(
            {blob.path: ("A", None) for _, blob in repo.index.iter_blobs()}
        )
        return changed_files

    for merge_base in repo.merge_base(
        repo.head.commit, target_branch_upstream_commit, all=True
    ):
        diffs = merge_base.diff(
            other=None,
            find_copies=True,
            find_copies_harder=True,
            find_renames=True,
        )
        for diff in diffs:
            if diff.change_type == "A":
                assert diff.b_path is not None
                changed_files[diff.b_path] = (diff.change_type, None)
            elif diff.change_type != "D":
                assert diff.b_path is not None
                assert diff.change_type is not None
                changed_files[diff.b_path] = (diff.change_type, diff.a_blob)

    return changed_files


def normalize_git_filename(filename: str | os.PathLike[str]) -> str | None:
    relpath = os.path.relpath(filename)
    if re.search(r"^\.\.(/|$)", relpath):
        return None
    return relpath


def find_blob(
    tree: "git.Tree", filename: str | os.PathLike[str]
) -> "Optional[git.Blob]":
    d1, d2 = os.path.split(filename)
    split = [d2]
    while d1:
        d1, d2 = os.path.split(d1)
        split.insert(0, d2)

    while len(split) > 1:
        component = split.pop(0)
        try:
            tree = next(t for t in tree.trees if t.name == component)
        except StopIteration:
            return None

    try:
        return next(blob for blob in tree.blobs if blob.name == split[0])
    except StopIteration:
        return None


def check_copyright(
    args: "argparse.Namespace", repo: "git.Repo | None"
) -> "Callable[[Linter, argparse.Namespace], None]":
    changed_files = get_changed_files(repo, args)

    def the_check(linter: "Linter", args: "argparse.Namespace") -> None:
        if not (git_filename := normalize_git_filename(linter.filename)):
            warnings.warn(
                f'File "{linter.filename}" is outside of current directory. '
                "Not running linter on it.",
                ConflictingFilesWarning,
            )
            return

        old_filename: str | os.PathLike[str] | None
        old_content: str | None
        try:
            change_type, changed_file = changed_files[git_filename]
        except KeyError:
            if force_spdx(args):
                change_type = "M"
                old_filename = linter.filename
                old_content = linter.content
            else:
                return
        else:
            if changed_file is None:
                old_filename = None
                old_content = None
            else:
                old_filename = changed_file.path
                old_content = changed_file.data_stream.read().decode()
        apply_copyright_check(
            repo, linter, args, change_type, old_filename, old_content
        )

    return the_check


@contextlib.contextmanager
def get_repository() -> "Generator[git.Repo | None]":
    import git

    ctx: "contextlib.AbstractContextManager[git.Repo | None]"
    try:
        repo = ctx = git.Repo()
    except git.InvalidGitRepositoryError:
        repo = None
        ctx = contextlib.nullcontext()
    with ctx:
        yield repo


def main() -> None:
    m = LintMain("verify-copyright")
    m.argparser.description = (
        "Verify that all files have had their copyright notices updated. Each "
        "file will be compared against the target branch (determined "
        "automatically or with the --target-branch argument) to decide "
        "whether or not they need a copyright update.\n\n"
        "--main-branch and --target-branch effectively control the same "
        "thing, but --target-branch has higher precedence and is meant only "
        "for a user-local override, while --main-branch is a project-wide "
        "setting. Both --main-branch and --target-branch may be specified."
    )
    m.argparser.add_argument(
        "--main-branch",
        metavar="<main branch>",
        help="main branch to use (defaults to main)",
        default="main",
    )
    m.argparser.add_argument(
        "--target-branch",
        metavar="<target branch>",
        help="target branch to check modified files against",
    )
    m.argparser.add_argument(
        "--spdx",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="require SPDX headers (yes by default)",
    )
    m.argparser.add_argument(
        "--force-spdx",
        action="store_true",
        help="enforce SPDX headers even if the file hasn't changed "
        "(implies --spdx)",
    )
    m.argparser.add_argument(
        "--spdx-license-identifier",
        metavar="<license identifier>",
        help="content of SPDX-License-Identifier header",
        default="Apache-2.0",
    )
    with get_repository() as repo, m.execute() as ctx:
        ctx.add_check(check_copyright(ctx.args, repo))


if __name__ == "__main__":
    main()
