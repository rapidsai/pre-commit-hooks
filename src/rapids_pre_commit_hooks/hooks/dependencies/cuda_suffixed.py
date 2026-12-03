# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import contextlib
import os
import re
from dataclasses import dataclass, field
from functools import cache
from textwrap import dedent
from typing import Optional, TYPE_CHECKING

from packaging.requirements import InvalidRequirement, Requirement

from ...utils.dependencies_yaml import (
    Handler,
    is_python_output_type,
)
from ...utils.yaml import (
    Anchor,
    is_reference_anchor,
    preserve_anchor,
    quote_string,
)
from rapids_metadata.remote import fetch_latest

if TYPE_CHECKING:
    import argparse
    from collections.abc import Generator

    import yaml

    from ... import Linter
    from rapids_metadata.metadata import RAPIDSMetadata, RAPIDSVersion


# Extra packages that need to have/not have the -cu* suffix that are not in
# RAPIDS
EXTRA_CUDA_SUFFIXED_PACKAGES: set[str] = {
    "xgboost",
}


@cache
def all_metadata() -> "RAPIDSMetadata":
    return fetch_latest()


def get_rapids_version(args: "argparse.Namespace") -> "RAPIDSVersion":
    md = all_metadata()
    return (
        md.versions[args.rapids_version]
        if args.rapids_version
        else md.get_current_version(os.getcwd(), args.rapids_version_file)
    )


AGENT_INSTRUCTIONS_PRELUDE = """\
CUDA-dependent RAPIDS packages normally have a CUDA suffix (-cu<cuda major>)
appended to them to distinguish which CUDA version the package was built for.
Since RAPIDS packages that depend on other RAPIDS packages can be built with
different CUDA versions, they must depend on the RAPIDS package that was built
with the same CUDA version. In addition, there are some circumstances (such as
devcontainers) in which RAPIDS packages are built without CUDA suffixes.

To distinguish between these different cases, dependencies.yaml files have a
convention for their matrix entries:

1. CUDA-dependent RAPIDS packages built with a CUDA suffix are built with
matrix entries cuda_suffixed: "true" and cuda: "<cuda version>".

2. CUDA-dependent RAPIDS packages built without a CUDA suffix are built with
matrix entry cuda_suffixed: "false".
"""


def agent_instructions_cuda_suffixed_common(
    package: "CUDASuffixedHandler.SuspiciousSuffixedPackage",
) -> str:
    return AGENT_INSTRUCTIONS_PRELUDE + dedent(f"""\


    Package "{package.req.name}" is a RAPIDS package with a CUDA suffix but
    was found in a "common" dependency list. Move it into a "specific"
    dependency list with matrix entries cuda_suffixed: "true" and a cuda
    field matching CUDA major version {package.cuda_major}. For example:

      - matrix:
          cuda_suffixed: "true"
          cuda: "{package.cuda_major}.*" # or "{package.cuda_major}.<cuda minor>"
        packages:
          - {quote_string(str(package.req), '"')}

    If such a dependency list already exists, add the package to it. If not,
    create it.
    """)  # noqa: E501


def agent_instructions_cuda_unsuffixed_common(
    package: "CUDASuffixedHandler.SuspiciousUnsuffixedPackage",
) -> str:
    req = Requirement(str(package.req))
    req.name = package.package

    return AGENT_INSTRUCTIONS_PRELUDE + dedent(f"""\


    Package "{package.package}" is a RAPIDS package with no CUDA suffix but
    was found in a "common" dependency list. Move it into a "specific"
    dependency list with matrix entry cuda_suffixed: "false". For example:

      - matrix:
          cuda_suffixed: "false"
        packages:
          - {quote_string(str(req), '"')}

    If such a dependency list already exists, add the package to it. If not,
    create it.
    """)


def agent_instructions_cuda_suffixed_missing_field(
    package: "CUDASuffixedHandler.SuspiciousSuffixedPackage",
) -> str:
    return AGENT_INSTRUCTIONS_PRELUDE + dedent(f"""\


    Package "{package.req.name}" is a RAPIDS package with a CUDA suffix but
    was found in a "specific" dependency list with no cuda_suffixed matrix
    entry. Move it into a "specific" dependency list with matrix entries
    cuda_suffixed: "true" and a cuda field matching CUDA major version
    {package.cuda_major}. For example:

      - matrix:
          cuda_suffixed: "true"
          cuda: "{package.cuda_major}.*" # or "{package.cuda_major}.<cuda minor>"
        packages:
          - {quote_string(str(package.req), '"')}

    If such a dependency list already exists, add the package to it. If not,
    create it.
    """)  # noqa: E501


def agent_instructions_cuda_unsuffixed_missing_field(
    package: "CUDASuffixedHandler.SuspiciousUnsuffixedPackage",
) -> str:
    req = Requirement(str(package.req))
    req.name = package.package

    return AGENT_INSTRUCTIONS_PRELUDE + dedent(f"""\


    Package "{package.package}" is a RAPIDS package with no CUDA suffix but
    was found in a "specific" dependency list with no cuda_suffixed matrix
    entry. Move it into a "specific" dependency list with matrix entry
    cuda_suffixed: "false". For example:

      - matrix:
          cuda_suffixed: "false"
        packages:
          - {quote_string(str(req), '"')}

    If such a dependency list already exists, add the package to it. If not,
    create it.
    """)


def agent_instructions_cuda_unsuffixed_reference_cuda_major(
    package: "CUDASuffixedHandler.SuspiciousUnsuffixedPackage",
    cuda_major: int,
) -> str:
    req = Requirement(str(package.req))
    req.name = f"{package.package}-cu{cuda_major}"

    return AGENT_INSTRUCTIONS_PRELUDE + dedent(f"""\


    Package "{package.package}" is a RAPIDS package with no CUDA suffix but
    was found in a "specific" dependency list with matrix entry
    cuda_suffixed: "true" and a cuda field matching major version
    {cuda_major}. The package is also an anchor reference, so it cannot be
    automatically fixed. Remove the anchor reference and change it to
    "{package.package}-cu{cuda_major}" while keeping all other parts of the
    requirement in place (version bounds, extras, and markers). For example:

      - matrix:
          cuda_suffixed: "true"
          cuda: "{cuda_major}.*" # or "{cuda_major}.<cuda minor>"
        packages:
          - {quote_string(str(req), '"')}

    """)


def agent_instructions_cuda_unsuffixed_reference_no_cuda_major(
    package: "CUDASuffixedHandler.SuspiciousUnsuffixedPackage",
) -> str:
    req = Requirement(str(package.req))
    req.name = f"{package.package}-cu13"

    return AGENT_INSTRUCTIONS_PRELUDE + dedent(f"""\


    Package "{package.package}" is a RAPIDS package with no CUDA suffix but
    was found in a "specific" dependency list with matrix entry
    cuda_suffixed: "true" and no cuda field (or an invalid cuda field). The
    package is also an anchor reference, so it cannot be automatically
    fixed. Remove the anchor reference, change it to
    "{package.package}-cu<cuda major>" while keeping all other parts of the
    requirement in place (version bounds, extras, and markers), and add a
    cuda field (or fix the invalid cuda field) matching the CUDA major
    version. For example, assuming CUDA major version 13:

      - matrix:
          cuda_suffixed: "true"
          cuda: "13.*" # or "13.<cuda minor>"
        packages:
          - {quote_string(str(req), '"')}

    """)


def agent_instructions_cuda_suffixed_reference(
    package: "CUDASuffixedHandler.SuspiciousSuffixedPackage",
) -> str:
    req = Requirement(str(package.req))
    req.name = package.package

    return AGENT_INSTRUCTIONS_PRELUDE + dedent(f"""\


    Package "{package.req.name}" is a RAPIDS package with a CUDA suffix but
    was found in a "specific" dependency list with matrix entry
    cuda_suffixed: "false". The package is also an anchor reference, so it
    cannot be automatically fixed. Remove the anchor reference and change
    it to "{package.package}" while keeping all other parts of the
    requirement in place (version bounds, extras, and markers). For example:

      - matrix:
          cuda_suffixed: "false"
        packages:
          - {quote_string(str(req), '"')}

    """)


def agent_instructions_cuda_major_missing(
    package: "CUDASuffixedHandler.SuspiciousUnsuffixedPackage",
) -> str:
    req = Requirement(str(package.req))
    req.name = f"{package.package}-cu13"

    return AGENT_INSTRUCTIONS_PRELUDE + dedent(f"""\


    Package "{package.package}" is a RAPIDS package with no CUDA suffix but
    was found in a "specific" dependency list with matrix entry
    cuda_suffixed: "true" and no cuda field (or an invalid cuda field).
    Change it to "{package.package}-cu<cuda major>" while keeping all other
    parts of the requirement in place (version bounds, extras, and markers)
    and add a cuda field (or fix the invalid cuda field) matching the CUDA
    major version. For example, assuming CUDA major version 13:

      - matrix:
          cuda_suffixed: "true"
          cuda: "13.*" # or "13.<cuda minor>"
        packages:
          - {quote_string(str(req), '"')}

    If such a dependency list already exists, add the package to it. If not,
    create it.
    """)


class CUDASuffixedHandler(Handler):
    @dataclass
    class SuspiciousSuffixedPackage:
        req: "Requirement"
        package: str
        suffix: str
        cuda_major: int
        anchor: "Optional[Anchor]"
        item: "yaml.ScalarNode"

    @dataclass
    class SuspiciousUnsuffixedPackage:
        req: "Requirement"
        package: str
        anchor: "Optional[Anchor]"
        item: "yaml.ScalarNode"

    @dataclass
    class CommonContext:
        common_key: "yaml.Node"

    @dataclass
    class CommonItemContext:
        has_python_output_type: bool = False
        suspicious_suffixed_packages: "list[CUDASuffixedHandler.SuspiciousSuffixedPackage]" = field(  # noqa: E501
            default_factory=list
        )
        suspicious_unsuffixed_packages: "list[CUDASuffixedHandler.SuspiciousUnsuffixedPackage]" = field(  # noqa: E501
            default_factory=list
        )

    @dataclass
    class SpecificItemContext:
        has_python_output_type: bool = False
        matrices_item_contexts: "list[CUDASuffixedHandler.MatricesItemContext]" = field(  # noqa: E501
            default_factory=list
        )

    @dataclass
    class MatricesItemContext:
        matrix_node: "Optional[yaml.Node]" = None
        cuda_suffixed_node: "Optional[yaml.Node]" = None
        cuda_suffixed: "Optional[bool]" = None
        cuda_node: "Optional[yaml.Node]" = None
        cuda_major: "Optional[int]" = None
        suspicious_suffixed_packages: "list[CUDASuffixedHandler.SuspiciousSuffixedPackage]" = field(  # noqa: E501
            default_factory=list
        )
        suspicious_unsuffixed_packages: "list[CUDASuffixedHandler.SuspiciousUnsuffixedPackage]" = field(  # noqa: E501
            default_factory=list
        )

    @dataclass
    class PackagesContext:
        parent_context: (
            "CUDASuffixedHandler.CommonItemContext | "
            "CUDASuffixedHandler.MatricesItemContext"
        )
        packages_is_reference_anchor: bool

    def __init__(self, linter: "Linter", args: "argparse.Namespace") -> None:
        self.linter = linter
        self.args = args

    def handle_output_type(
        self,
        output_types_context: (
            "CUDASuffixedHandler.CommonItemContext | "
            "CUDASuffixedHandler.SpecificItemContext"
        ),
        item: "yaml.Node",
    ) -> None:
        if is_python_output_type(item.value):
            output_types_context.has_python_output_type = True

    @contextlib.contextmanager
    def handle_common(
        self,
        dependency_set_context: None,  # noqa: ARG002
        key: "yaml.Node",
        value: "yaml.Node",  # noqa: ARG002
    ) -> "Generator[CUDASuffixedHandler.CommonContext]":
        context = CUDASuffixedHandler.CommonContext(key)
        yield context

    @contextlib.contextmanager
    def handle_common_item(
        self,
        common_context: "CUDASuffixedHandler.CommonContext",
        item: "yaml.Node",  # noqa: ARG002
    ) -> "Generator[CUDASuffixedHandler.CommonItemContext]":
        context = CUDASuffixedHandler.CommonItemContext()
        yield context

        if context.has_python_output_type:
            for suffixed in context.suspicious_suffixed_packages:
                w = self.linter.add_warning(
                    (
                        suffixed.item.start_mark.index,
                        suffixed.item.end_mark.index,
                    ),
                    f'package "{suffixed.package}" in common dependency set',
                )
                w.add_agent_instructions(
                    agent_instructions_cuda_suffixed_common(suffixed)
                )
                w.add_note(
                    (
                        common_context.common_key.start_mark.index,
                        common_context.common_key.end_mark.index,
                    ),
                    "place in a specific dependency set with "
                    'cuda_suffixed: "true" instead',
                )
            for unsuffixed in context.suspicious_unsuffixed_packages:
                w = self.linter.add_warning(
                    (
                        unsuffixed.item.start_mark.index,
                        unsuffixed.item.end_mark.index,
                    ),
                    f'package "{unsuffixed.package}" in common dependency set',
                )
                w.add_agent_instructions(
                    agent_instructions_cuda_unsuffixed_common(unsuffixed)
                )
                w.add_note(
                    (
                        common_context.common_key.start_mark.index,
                        common_context.common_key.end_mark.index,
                    ),
                    "place in a specific dependency set with "
                    'cuda_suffixed: "false" instead',
                )

    @contextlib.contextmanager
    def handle_specific_item(
        self,
        specific_context: None,  # noqa: ARG002
        item: "yaml.Node",  # noqa: ARG002
    ) -> "Generator[CUDASuffixedHandler.SpecificItemContext]":
        context = CUDASuffixedHandler.SpecificItemContext()
        yield context

        if context.has_python_output_type:
            for matrices_item_context in context.matrices_item_contexts:
                if matrices_item_context.cuda_suffixed is None:
                    for (
                        suffixed
                    ) in matrices_item_context.suspicious_suffixed_packages:
                        w = self.linter.add_warning(
                            (
                                suffixed.item.start_mark.index,
                                suffixed.item.end_mark.index,
                            ),
                            f'package "{suffixed.package}" in specific '
                            "dependency set with no cuda_suffixed field",
                        )
                        w.add_agent_instructions(
                            agent_instructions_cuda_suffixed_missing_field(
                                suffixed
                            )
                        )
                        if matrices_item_context.matrix_node:
                            w.add_note(
                                (
                                    matrices_item_context.matrix_node.start_mark.index,
                                    matrices_item_context.matrix_node.end_mark.index,
                                ),
                                "place in a specific dependency set with "
                                'cuda_suffixed: "true" instead',
                            )
                    for (
                        unsuffixed
                    ) in matrices_item_context.suspicious_unsuffixed_packages:
                        w = self.linter.add_warning(
                            (
                                unsuffixed.item.start_mark.index,
                                unsuffixed.item.end_mark.index,
                            ),
                            f'package "{unsuffixed.package}" in specific '
                            "dependency set "
                            "with no cuda_suffixed field",
                        )
                        w.add_agent_instructions(
                            agent_instructions_cuda_unsuffixed_missing_field(
                                unsuffixed
                            )
                        )
                        if matrices_item_context.matrix_node:
                            w.add_note(
                                (
                                    matrices_item_context.matrix_node.start_mark.index,
                                    matrices_item_context.matrix_node.end_mark.index,
                                ),
                                "place in a specific dependency set with "
                                'cuda_suffixed: "false" instead',
                            )
                elif matrices_item_context.cuda_suffixed:
                    if matrices_item_context.cuda_major:
                        for suffixed in (
                            matrices_item_context.suspicious_suffixed_packages
                        ):
                            if (
                                suffixed.suffix
                                != f"-cu{matrices_item_context.cuda_major}"
                            ):
                                w = self.linter.add_warning(
                                    (
                                        suffixed.item.start_mark.index,
                                        suffixed.item.end_mark.index,
                                    ),
                                    f'package "{suffixed.package}" '
                                    "has wrong -cu* suffix",
                                )
                                req = suffixed.req
                                req.name = (
                                    f"{suffixed.package}"
                                    f"-cu{matrices_item_context.cuda_major}"
                                )
                                w.add_replacement(
                                    (
                                        suffixed.item.start_mark.index,
                                        suffixed.item.end_mark.index,
                                    ),
                                    preserve_anchor(
                                        quote_string(
                                            str(req), suffixed.item.style
                                        ),
                                        suffixed.anchor,
                                    ),
                                )
                    for (
                        unsuffixed
                    ) in matrices_item_context.suspicious_unsuffixed_packages:
                        w = self.linter.add_warning(
                            (
                                unsuffixed.item.start_mark.index,
                                unsuffixed.item.end_mark.index,
                            ),
                            f'package "{unsuffixed.package}" in specific '
                            'dependency set with cuda_suffixed: "true"',
                        )
                        if is_reference_anchor(unsuffixed.anchor):
                            if matrices_item_context.cuda_major is not None:
                                w.add_agent_instructions(
                                    agent_instructions_cuda_unsuffixed_reference_cuda_major(
                                        unsuffixed,
                                        matrices_item_context.cuda_major,
                                    )
                                )
                            else:
                                w.add_agent_instructions(
                                    agent_instructions_cuda_unsuffixed_reference_no_cuda_major(
                                        unsuffixed
                                    )
                                )
                            if matrices_item_context.matrix_node:
                                w.add_note(
                                    (
                                        matrices_item_context.matrix_node.start_mark.index,
                                        matrices_item_context.matrix_node.end_mark.index,
                                    ),
                                    "place in a specific dependency set with "
                                    'cuda_suffixed: "false" instead',
                                )
                        elif matrices_item_context.cuda_major:
                            req = unsuffixed.req
                            req.name = (
                                f"{unsuffixed.package}"
                                f"-cu{matrices_item_context.cuda_major}"
                            )
                            w.add_replacement(
                                (
                                    unsuffixed.item.start_mark.index,
                                    unsuffixed.item.end_mark.index,
                                ),
                                preserve_anchor(
                                    quote_string(
                                        str(req), unsuffixed.item.style
                                    ),
                                    unsuffixed.anchor,
                                ),
                            )
                        else:
                            w.add_agent_instructions(
                                agent_instructions_cuda_major_missing(
                                    unsuffixed
                                )
                            )
                            matrix_node = matrices_item_context.matrix_node
                            if matrix_node:
                                w.add_note(
                                    (
                                        matrix_node.start_mark.index,
                                        matrix_node.end_mark.index,
                                    ),
                                    "add a cuda matrix field and add matching "
                                    "-cu* suffix to package name",
                                )
                else:
                    for (
                        suffixed
                    ) in matrices_item_context.suspicious_suffixed_packages:
                        w = self.linter.add_warning(
                            (
                                suffixed.item.start_mark.index,
                                suffixed.item.end_mark.index,
                            ),
                            f'package "{suffixed.package}" in specific '
                            "dependency set "
                            'with cuda_suffixed: "false"',
                        )
                        if is_reference_anchor(suffixed.anchor):
                            w.add_agent_instructions(
                                agent_instructions_cuda_suffixed_reference(
                                    suffixed
                                )
                            )
                            if matrices_item_context.matrix_node:
                                w.add_note(
                                    (
                                        matrices_item_context.matrix_node.start_mark.index,
                                        matrices_item_context.matrix_node.end_mark.index,
                                    ),
                                    "place in a specific dependency set with "
                                    'cuda_suffixed: "true" instead',
                                )
                        else:
                            req = suffixed.req
                            req.name = suffixed.package
                            w.add_replacement(
                                (
                                    suffixed.item.start_mark.index,
                                    suffixed.item.end_mark.index,
                                ),
                                preserve_anchor(
                                    quote_string(
                                        str(req), suffixed.item.style
                                    ),
                                    suffixed.anchor,
                                ),
                            )

    @contextlib.contextmanager
    def handle_matrices_item(
        self,
        matrices_context: "CUDASuffixedHandler.SpecificItemContext",
        item: "yaml.Node",  # noqa: ARG002
    ) -> "Generator[CUDASuffixedHandler.MatricesItemContext]":
        context = CUDASuffixedHandler.MatricesItemContext()
        yield context

        matrices_context.matrices_item_contexts.append(context)

    @contextlib.contextmanager
    def handle_matrix(
        self,
        matrices_item_context: "CUDASuffixedHandler.MatricesItemContext",
        key: "yaml.Node",
        value: "yaml.Node",  # noqa: ARG002
    ) -> "Generator[CUDASuffixedHandler.MatricesItemContext]":
        matrices_item_context.matrix_node = key
        yield matrices_item_context

    def handle_matrix_item(
        self,
        matrix_context: "CUDASuffixedHandler.MatricesItemContext",
        key: "yaml.Node",
        value: "yaml.Node",
    ) -> None:
        if key.value == "cuda_suffixed":
            matrix_context.cuda_suffixed_node = value
            if value.value == "true":
                matrix_context.cuda_suffixed = True
            elif value.value == "false":
                matrix_context.cuda_suffixed = False
        elif key.value == "cuda" and (
            match := re.search(r"^(?P<major>[0-9]+)", value.value)
        ):
            matrix_context.cuda_node = value
            matrix_context.cuda_major = int(match.group("major"))

    def handle_packages(
        self,
        common_or_matrices_item_context: (
            "CUDASuffixedHandler.CommonItemContext | "
            "CUDASuffixedHandler.MatricesItemContext"
        ),
        anchor: "Optional[Anchor]",
        key: "yaml.Node",  # noqa: ARG002
        value: "yaml.Node",  # noqa: ARG002
    ) -> "contextlib.nullcontext[CUDASuffixedHandler.PackagesContext]":
        return contextlib.nullcontext(
            CUDASuffixedHandler.PackagesContext(
                common_or_matrices_item_context, is_reference_anchor(anchor)
            )
        )

    def handle_package(
        self,
        packages_context: "CUDASuffixedHandler.PackagesContext",
        anchor: "Optional[Anchor]",
        item: "yaml.ScalarNode",
    ) -> None:
        if packages_context.packages_is_reference_anchor:
            return

        try:
            req = Requirement(item.value)
        except InvalidRequirement:
            return

        cuda_suffixed_packages = (
            get_rapids_version(self.args).cuda_suffixed_packages
            | EXTRA_CUDA_SUFFIXED_PACKAGES
        )

        if req.name in cuda_suffixed_packages:
            packages_context.parent_context.suspicious_unsuffixed_packages.append(
                CUDASuffixedHandler.SuspiciousUnsuffixedPackage(
                    req, req.name, anchor, item
                )
            )
        elif (
            match := re.search(
                r"^(?P<package>.*)(?P<suffix>-cu(?P<cuda_major>[0-9]+))$",
                req.name,
            )
        ) and match.group("package") in cuda_suffixed_packages:
            packages_context.parent_context.suspicious_suffixed_packages.append(
                CUDASuffixedHandler.SuspiciousSuffixedPackage(
                    req,
                    match.group("package"),
                    match.group("suffix"),
                    int(match.group("cuda_major")),
                    anchor,
                    item,
                )
            )
