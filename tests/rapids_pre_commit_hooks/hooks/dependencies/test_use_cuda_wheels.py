# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from unittest.mock import Mock

import pytest
from packaging.requirements import Requirement

from rapids_pre_commit_hooks import Linter
from rapids_pre_commit_hooks.hooks.dependencies.use_cuda_wheels import (
    UseCUDAWheelsHandler,
    is_cupy_ctk_package,
    is_cuda_bindings_all_package,
    is_cuda_tile_tileiras_package,
    is_nvidia_library_package,
    is_nvidia_nvimgcodec_package_with_extras,
    is_package_with_cu_extras,
)
from rapids_pre_commit_hooks.utils import dependencies_yaml
from rapids_pre_commit_hooks.utils.yaml import (
    Anchor,
    AnchorType,
    load_with_anchors,
)
from rapids_pre_commit_hooks_test_utils import (
    find_yaml_node_for_span,
    parse_named_spans,
    zip_expected_warnings,
)


@pytest.mark.parametrize(
    ["name", "expected_result"],
    [
        pytest.param("cuda-toolkit", "cuda-toolkit", id="cuda-toolkit"),
        pytest.param(
            "cuda-toolkit[cufile]",
            "cuda-toolkit",
            id="cuda-toolkit-extra",
        ),
        pytest.param("cuda-toolkit-cu12", None, id="cuda-toolkit-cu12"),
        pytest.param("nvidia-curand", "nvidia-curand", id="nvidia-curand"),
        pytest.param(
            "nvidia-curand-cu12",
            "nvidia-curand-cu12",
            id="nvidia-curand-cu12",
        ),
        pytest.param(
            "nvidia-curand-cu13",
            "nvidia-curand-cu13",
            id="nvidia-curand-cu13",
        ),
        pytest.param(
            "nvidia-curand-cu13a", None, id="nvidia-curand-cu13-suffix"
        ),
        pytest.param(
            "anvidia-curand-cu13", None, id="nvidia-curand-cu13-prefix"
        ),
        pytest.param("other-package", None, id="other-package"),
        pytest.param("other-package-cu13", None, id="other-package-cu13"),
    ],
)
def test_is_nvidia_library_package(name, expected_result):
    assert is_nvidia_library_package(Requirement(name)) == expected_result


@pytest.mark.parametrize(
    ["name", "expected_result"],
    [
        pytest.param(
            "cupy-cuda12x[ctk]",
            "cupy-cuda12x[ctk]",
            id="cupy-cuda12x-ctk",
        ),
        pytest.param(
            "cupy-cuda13x[ctk]",
            "cupy-cuda13x[ctk]",
            id="cupy-cuda13x-ctk",
        ),
        pytest.param(
            "cupy-cuda12x[ctk,other]",
            "cupy-cuda12x[ctk]",
            id="cupy-cuda12x-ctk-and-other",
        ),
        pytest.param(
            "cupy-cuda12x[other,ctk]",
            "cupy-cuda12x[ctk]",
            id="cupy-cuda12x-other-and-ctk",
        ),
        pytest.param("cupy-cuda12x[other]", None, id="cupy-cuda12x-other"),
        pytest.param(
            "cupy-cuda12x[ctk-other]", None, id="cupy-cuda12x-false-ctk"
        ),
        pytest.param("cupy-cuda12x", None, id="cupy-cuda12x-no-extras"),
        pytest.param("other-package", None, id="other-package"),
        pytest.param("other-package[ctk]", None, id="other-package-ctk"),
    ],
)
def test_is_cupy_ctk_package(name, expected_result):
    assert is_cupy_ctk_package(Requirement(name)) == expected_result


@pytest.mark.parametrize(
    ["name", "expected_result"],
    [
        pytest.param("other-package", None, id="other-package"),
        pytest.param("numba-cuda-mlir", None, id="numba-cuda-mlir-no-extras"),
        pytest.param(
            "numba-cuda-mlir[other-extra]",
            None,
            id="numba-cuda-mlir-other-extras",
        ),
        pytest.param(
            "numba-cuda-mlir[cu12]",
            "numba-cuda-mlir[cu12]",
            id="numba-cuda-mlir-cu-extras",
        ),
        pytest.param(
            "numba-cuda-mlir[cu13,other-extra,cu12]",
            "numba-cuda-mlir[cu12,cu13]",
            id="numba-cuda-mlir-many-extras",
        ),
        pytest.param(
            "cuda-core[cu12]",
            "cuda-core[cu12]",
            id="cuda-core-cu-extras",
        ),
        pytest.param(
            "dask-cuda[cu12]",
            "dask-cuda[cu12]",
            id="dask-cuda-cu-extras",
        ),
    ],
)
def test_package_with_cu_extras(name, expected_result):
    assert is_package_with_cu_extras(Requirement(name)) == expected_result


@pytest.mark.parametrize(
    ["name", "expected_result"],
    [
        pytest.param(
            "cuda-tile[tileiras]",
            "cuda-tile[tileiras]",
            id="tileiras",
        ),
        pytest.param(
            "cuda-tile[other,tileiras]",
            "cuda-tile[tileiras]",
            id="multiple-extras",
        ),
        pytest.param("cuda-tile", None, id="no-extras"),
        pytest.param("cuda-tile[other]", None, id="other-extra"),
        pytest.param("other-package[tileiras]", None, id="other-package"),
    ],
)
def test_is_cuda_tile_tileiras_package(name, expected_result):
    assert is_cuda_tile_tileiras_package(Requirement(name)) == expected_result


@pytest.mark.parametrize(
    ["name", "expected_result"],
    [
        pytest.param("cuda-bindings[all]", "cuda-bindings[all]", id="all"),
        pytest.param(
            "cuda-bindings[other,all]",
            "cuda-bindings[all]",
            id="multiple-extras",
        ),
        pytest.param("cuda-bindings", None, id="no-extras"),
        pytest.param("cuda-bindings[other]", None, id="other-extra"),
        pytest.param("other-package[all]", None, id="other-package"),
    ],
)
def test_is_cuda_bindings_all_package(name, expected_result):
    assert is_cuda_bindings_all_package(Requirement(name)) == expected_result


@pytest.mark.parametrize(
    ["name", "expected_result"],
    [
        pytest.param(
            "nvidia-nvimgcodec-cu12[nvjpeg]",
            "nvidia-nvimgcodec-cu12[nvjpeg]",
            id="nvjpeg",
        ),
        pytest.param(
            "nvidia-nvimgcodec-cu13[nvtiff]",
            "nvidia-nvimgcodec-cu13[nvtiff]",
            id="nvtiff",
        ),
        pytest.param(
            "nvidia-nvimgcodec-cu12[all]",
            "nvidia-nvimgcodec-cu12[all]",
            id="all",
        ),
        pytest.param(
            "nvidia-nvimgcodec-cu13[nvjpeg,other,nvtiff,all]",
            "nvidia-nvimgcodec-cu13[all,nvjpeg,nvtiff]",
            id="multiple-extras",
        ),
        pytest.param("nvidia-nvimgcodec-cu12", None, id="no-extras"),
        pytest.param("nvidia-nvimgcodec-cu12[other]", None, id="other-extra"),
        pytest.param("nvidia-nvimgcodec[nvjpeg]", None, id="no-cuda-suffix"),
        pytest.param(
            "nvidia-nvimgcodec-cu12x[all]", None, id="invalid-suffix"
        ),
        pytest.param("other-package[all]", None, id="other-package"),
    ],
)
def test_is_nvidia_nvimgcodec_package_with_extras(name, expected_result):
    assert (
        is_nvidia_nvimgcodec_package_with_extras(Requirement(name))
        == expected_result
    )


class TestUseCUDAWheelsHandler:
    @pytest.mark.parametrize(
        [
            "content",
            "has_python_output_type",
            "suspicious_package_names",
            "expected_warnings",
        ],
        [
            pytest.param(
                """\
                + common:
                : ~~~~~~common_key
                +   packages:
                :   >common
                +     - package1
                +     - package2
                +     - package3
                :                !common
                """,
                True,
                [],
                [],
                id="no-suspicious-packages",
            ),
            pytest.param(
                """\
                + common:
                : ~~~~~~warnings.0.notes.0
                : ~~~~~~common_key
                +   packages:
                :   >common
                +     - package1
                +     - package2
                :       ~~~~~~~~warnings.0.warning
                :       ~~~~~~~~packages.0
                +     - package3
                :                !common
                """,
                True,
                ["package2"],
                [
                    {
                        "warning": 'package "package2" in common dependency '
                        "set",
                        "notes": [
                            "place in a specific dependency set with "
                            'use_cuda_wheels: "true" instead',
                        ],
                    },
                ],
                id="suspicious-packages",
            ),
            pytest.param(
                """\
                + common:
                : ~~~~~~common_key
                +   packages:
                :   >common
                +     - package2
                :       ~~~~~~~~packages.0
                :                !common
                """,
                False,
                ["package2"],
                [],
                id="non-python-output",
            ),
        ],
    )
    def test_handle_common(
        self,
        content,
        has_python_output_type,
        suspicious_package_names,
        expected_warnings,
    ):
        content, spans = parse_named_spans(content, dict)

        args = Mock()
        linter = Linter("dependencies.yaml", content, "verify-dependencies")
        composed, _ = load_with_anchors(content)
        common_key = find_yaml_node_for_span(composed, spans["common_key"])
        common = find_yaml_node_for_span(composed, spans["common"])

        handler = UseCUDAWheelsHandler(linter, args)
        with handler.handle_common(
            Mock(), common_key, common
        ) as common_context:
            with handler.handle_common_item(
                common_context, common
            ) as item_context:
                item_context.has_python_output_type = has_python_output_type
                item_context.suspicious_packages.extend(
                    zip(
                        (
                            find_yaml_node_for_span(composed, span)
                            for span in spans.get("packages", [])
                        ),
                        suspicious_package_names,
                        strict=True,
                    )
                )

        assert linter.warnings == zip_expected_warnings(
            spans.get("warnings", []), expected_warnings
        )

    @pytest.mark.parametrize(
        [
            "content",
            "has_use_cuda_wheels",
            "suspicious_package_names",
            "expected_warnings",
        ],
        [
            pytest.param(
                """\
                + matrix:
                +   use_cuda_wheels: "true"
                :                    ~~~~~~use_cuda_wheels
                + packages:
                +   - package1
                +   - package2
                :     ~~~~~~~~packages.0
                +   - package3
                """,
                True,
                ["package2"],
                [],
                id="use-cuda-wheels-true",
            ),
            pytest.param(
                """\
                + matrix:
                +   use_cuda_wheels: "false"
                :                    ~~~~~~~use_cuda_wheels
                :                    ~~~~~~~warnings.0.notes.0
                + packages:
                +   - package1
                +   - package2
                :     ~~~~~~~~packages.0
                :     ~~~~~~~~warnings.0.warning
                +   - package3
                """,
                False,
                ["package2"],
                [
                    {
                        "warning": 'package "package2" in specific dependency '
                        'set without use_cuda_wheels: "true"',
                        "notes": [
                            "place in a specific dependency set with "
                            'use_cuda_wheels: "true" instead',
                        ],
                    },
                ],
                id="use-cuda-wheels-false",
            ),
            pytest.param(
                """\
                + matrix:
                : ~~~~~~use_cuda_wheels
                : ~~~~~~warnings.0.notes.0
                +   other_key: "other_value"
                + packages:
                +   - package1
                +   - package2
                :     ~~~~~~~~packages.0
                :     ~~~~~~~~warnings.0.warning
                +   - package3
                """,
                False,
                ["package2"],
                [
                    {
                        "warning": 'package "package2" in specific dependency '
                        'set without use_cuda_wheels: "true"',
                        "notes": [
                            "place in a specific dependency set with "
                            'use_cuda_wheels: "true" instead',
                        ],
                    },
                ],
                id="no-use-cuda-wheels",
            ),
            pytest.param(
                """\
                + packages:
                : ~~~~~~~~use_cuda_wheels
                : ~~~~~~~~warnings.0.notes.0
                +   - package1
                +   - package2
                :     ~~~~~~~~packages.0
                :     ~~~~~~~~warnings.0.warning
                +   - package3
                """,
                False,
                ["package2"],
                [
                    {
                        "warning": 'package "package2" in specific dependency '
                        'set without use_cuda_wheels: "true"',
                        "notes": [
                            "place in a specific dependency set with "
                            'use_cuda_wheels: "true" instead',
                        ],
                    },
                ],
                id="no-matrix",
            ),
            pytest.param(
                """\
                + packages:
                : ~~~~~~~~use_cuda_wheels
                +   - package1
                +   - package2
                +   - package3
                """,
                False,
                [],
                [],
                id="no-suspicious-packages",
            ),
        ],
    )
    def test_handle_matrices_item(
        self,
        content,
        has_use_cuda_wheels,
        suspicious_package_names,
        expected_warnings,
    ):
        content, spans = parse_named_spans(content, dict)

        args = Mock()
        linter = Linter("dependencies.yaml", content, "verify-dependencies")
        composed, _ = load_with_anchors(content)

        handler = UseCUDAWheelsHandler(linter, args)
        with handler.handle_specific_item(Mock(), composed) as item_context:
            item_context.has_python_output_type = True
            with handler.handle_matrices_item(
                item_context, composed
            ) as matrices_item_context:
                matrices_item_context.has_use_cuda_wheels = has_use_cuda_wheels
                matrices_item_context.use_cuda_wheels_node = (
                    find_yaml_node_for_span(composed, use_cuda_wheels_span)
                    if (use_cuda_wheels_span := spans.get("use_cuda_wheels"))
                    else None
                )
                matrices_item_context.suspicious_packages.extend(
                    zip(
                        (
                            find_yaml_node_for_span(composed, span)
                            for span in spans.get("packages", [])
                        ),
                        suspicious_package_names,
                        strict=True,
                    )
                )

        assert linter.warnings == zip_expected_warnings(
            spans.get("warnings", []), expected_warnings
        )

    def test_handle_matrix(self):
        content, spans = parse_named_spans(
            """\
            + packages: []
            : ~~~~~~~~original_node
            + matrix:
            : ~~~~~~node
            : ~~~~~~matrix_key
            +     key_1: value_1
            :     >matrix
            +     key_2: value_2
            :                    !matrix
            """
        )

        args = Mock()
        linter = Linter("dependencies.yaml", content, "verify-dependencies")
        composed, _ = load_with_anchors(content)
        matrix_key = find_yaml_node_for_span(composed, spans["matrix_key"])
        matrix = find_yaml_node_for_span(composed, spans["matrix"])

        handler = UseCUDAWheelsHandler(linter, args)
        original_node = find_yaml_node_for_span(
            composed, spans["original_node"]
        )
        node = find_yaml_node_for_span(composed, spans["node"])
        with handler.handle_matrix(
            Mock(use_cuda_wheels_node=original_node), matrix_key, matrix
        ) as matrix_context:
            assert matrix_context.use_cuda_wheels_node == node

    @pytest.mark.parametrize(
        ["content", "expected_has_use_cuda_wheels"],
        [
            pytest.param(
                """\
                + use_cuda_wheels: "false"
                :                  ~~~~~~~node
                : ~~~~~~~~~~~~~~~matrix_item_key
                :                  ~~~~~~~matrix_item
                """,
                False,
                id="use-cuda-wheels-false",
            ),
            pytest.param(
                """\
                + use_cuda_wheels: "true"
                :                  ~~~~~~node
                : ~~~~~~~~~~~~~~~matrix_item_key
                :                  ~~~~~~matrix_item
                """,
                True,
                id="use-cuda-wheels-true",
            ),
            pytest.param(
                """\
                + other_key: "other_value"
                : ~~~~~~~~~matrix_item_key
                :            ~~~~~~~~~~~~~matrix_item
                """,
                False,
                id="other",
            ),
        ],
    )
    def test_handle_matrix_item(self, content, expected_has_use_cuda_wheels):
        content, spans = parse_named_spans(content, dict)

        args = Mock()
        linter = Linter("dependencies.yaml", content, "verify-dependencies")
        composed, _ = load_with_anchors(content)
        matrix_item_key = find_yaml_node_for_span(
            composed, spans["matrix_item_key"]
        )
        matrix_item = find_yaml_node_for_span(composed, spans["matrix_item"])

        handler = UseCUDAWheelsHandler(linter, args)
        matrix_context = Mock(
            use_cuda_wheels_node=None, has_use_cuda_wheels=False
        )
        handler.handle_matrix_item(
            matrix_context, matrix_item_key, matrix_item
        )
        expected_use_cuda_wheels_node = (
            find_yaml_node_for_span(composed, node_span)
            if (node_span := spans.get("node"))
            else None
        )
        assert matrix_context.use_cuda_wheels_node == (
            matrix_item if expected_use_cuda_wheels_node else None
        )
        assert (
            matrix_context.has_use_cuda_wheels == expected_has_use_cuda_wheels
        )

    @pytest.mark.parametrize(
        ["content", "anchor", "packages_is_reference_anchor"],
        [
            pytest.param(
                """\
                + matrix: {}
                : ~~~~~~original_node
                : ~~~~~~node
                + packages: []
                : ~~~~~~~~packages_key
                :           ~~packages
                """,
                None,
                False,
                id="matrix-node",
            ),
            pytest.param(
                """\
                + packages: []
                : ~~~~~~~~node
                : ~~~~~~~~packages_key
                :           ~~packages
                """,
                None,
                False,
                id="no-matrix-node",
            ),
            pytest.param(
                """\
                + matrix: {}
                : ~~~~~~original_node
                : ~~~~~~node
                + packages: []
                : ~~~~~~~~packages_key
                :           ~~packages
                """,
                Anchor(AnchorType.DEFINITION, "packages"),
                False,
                id="anchor-definition",
            ),
            pytest.param(
                """\
                + matrix: {}
                : ~~~~~~original_node
                : ~~~~~~node
                + packages: []
                : ~~~~~~~~packages_key
                :           ~~packages
                """,
                Anchor(AnchorType.REFERENCE, "packages"),
                True,
                id="anchor-reference",
            ),
        ],
    )
    def test_handle_packages(
        self, content, anchor, packages_is_reference_anchor
    ):
        content, spans = parse_named_spans(content)

        args = Mock()
        linter = Linter("dependencies.yaml", content, "verify-dependencies")
        composed, _ = load_with_anchors(content)
        packages_key = find_yaml_node_for_span(composed, spans["packages_key"])
        packages = find_yaml_node_for_span(composed, spans["packages"])

        original_node = (
            find_yaml_node_for_span(composed, span)
            if (span := spans.get("original_node"))
            else None
        )
        node = find_yaml_node_for_span(composed, spans["node"])

        handler = UseCUDAWheelsHandler(linter, args)
        with handler.handle_packages(
            Mock(use_cuda_wheels_node=original_node),
            anchor,
            packages_key,
            packages,
        ) as packages_context:
            assert packages_context.parent_context.use_cuda_wheels_node == node
            assert (
                packages_context.packages_is_reference_anchor
                == packages_is_reference_anchor
            )

    @pytest.mark.parametrize(
        [
            "content",
            "anchor",
            "packages_is_reference_anchor",
            "expected_node",
            "expected_name",
        ],
        [
            pytest.param(
                "cuda-toolkit==13.0",
                None,
                False,
                True,
                "cuda-toolkit",
                id="cuda-toolkit",
            ),
            pytest.param(
                "cuda-toolkit[cufile]==13.0",
                None,
                False,
                True,
                "cuda-toolkit",
                id="cuda-toolkit-extras",
            ),
            pytest.param(
                "cupy-cuda12x[ctk]",
                None,
                False,
                True,
                "cupy-cuda12x[ctk]",
                id="cupy-ctk",
            ),
            pytest.param(
                "cupy-cuda13x[ctk,other]",
                None,
                False,
                True,
                "cupy-cuda13x[ctk]",
                id="cupy-ctk-and-other",
            ),
            pytest.param(
                "cupy-cuda13x[other]",
                None,
                False,
                False,
                None,
                id="cupy-others",
            ),
            pytest.param(
                "cupy-cuda13x",
                None,
                False,
                False,
                None,
                id="cupy-no-extras",
            ),
            pytest.param(
                "other-package",
                None,
                False,
                False,
                None,
                id="other-package",
            ),
            pytest.param(
                "cuda-toolkit==13.0",
                Anchor(AnchorType.DEFINITION, "cuda_toolkit"),
                False,
                True,
                "cuda-toolkit",
                id="anchor-definition",
            ),
            pytest.param(
                "cuda-toolkit==13.0",
                Anchor(AnchorType.REFERENCE, "cuda_toolkit"),
                False,
                True,
                "cuda-toolkit",
                id="anchor-reference",
            ),
            pytest.param(
                "numba-cuda-mlir",
                None,
                False,
                False,
                None,
                id="numba-cuda-mlir-no-extras",
            ),
            pytest.param(
                "numba-cuda-mlir[cu13,other-extra,cu12]",
                None,
                False,
                True,
                "numba-cuda-mlir[cu12,cu13]",
                id="numba-cuda-mlir-many-extras",
            ),
            pytest.param(
                "cuda-core[cu12]",
                None,
                False,
                True,
                "cuda-core[cu12]",
                id="cuda-core-cu-extras",
            ),
            pytest.param(
                "cuda-tile[other,tileiras]",
                None,
                False,
                True,
                "cuda-tile[tileiras]",
                id="cuda-tile-tileiras",
            ),
            pytest.param(
                "cuda-bindings[all,other]",
                None,
                False,
                True,
                "cuda-bindings[all]",
                id="cuda-bindings-all",
            ),
            pytest.param(
                "nvidia-nvimgcodec-cu12[nvtiff,other,nvjpeg,all]",
                None,
                False,
                True,
                "nvidia-nvimgcodec-cu12[all,nvjpeg,nvtiff]",
                id="nvimgcodec-extras",
            ),
        ],
    )
    def test_handle_package(
        self,
        content,
        anchor,
        packages_is_reference_anchor,
        expected_node,
        expected_name,
    ):
        args = Mock()
        linter = Linter("dependencies.yaml", content, "verify-dependencies")
        package_node, _ = load_with_anchors(content)

        handler = UseCUDAWheelsHandler(linter, args)
        packages_context = Mock(
            parent_context=Mock(suspicious_packages=[]),
            packages_is_reference_anchor=packages_is_reference_anchor,
        )
        handler.handle_package(packages_context, anchor, package_node)
        assert packages_context.parent_context.suspicious_packages == (
            [(package_node, expected_name)] if expected_node else []
        )


@pytest.mark.parametrize(
    ["content", "warnings"],
    [
        pytest.param(
            """\
            + dependencies:
            +   file_set:
            +     common:
            :     ~~~~~~warnings.0.notes.0
            :     ~~~~~~warnings.1.notes.0
            +       - output_types: pyproject
            +         packages:
            +           - cuda-toolkit==13.0
            :             ~~~~~~~~~~~~~~~~~~warnings.0.warning
            +           - cupy-cuda13x[ctk]
            :             ~~~~~~~~~~~~~~~~~warnings.1.warning
            """,
            [
                {
                    "warning": 'package "cuda-toolkit" in common dependency '
                    "set",
                    "notes": [
                        "place in a specific dependency set with "
                        'use_cuda_wheels: "true" instead',
                    ],
                },
                {
                    "warning": 'package "cupy-cuda13x[ctk]" in common '
                    "dependency set",
                    "notes": [
                        "place in a specific dependency set with "
                        'use_cuda_wheels: "true" instead',
                    ],
                },
            ],
            id="common-bad-packages",
        ),
        pytest.param(
            """\
            + dependencies:
            +   file_set:
            +     common:
            +       - output_types: conda
            +         packages:
            +           - cuda-toolkit==13.0
            +           - cupy-cuda13x[ctk]
            """,
            [],
            id="common-non-python-output",
        ),
        pytest.param(
            """\
            + dependencies:
            +   file_set:
            +     common:
            +       - output_types: pyproject
            +         packages:
            +           - cupy-cuda13x
            +           - other-package
            """,
            [],
            id="common-no-bad-packages",
        ),
        pytest.param(
            """\
            + dependencies:
            +   file_set:
            +     specific:
            +       - output_types: pyproject
            +         matrices:
            +           - matrix:
            +               use_cuda_wheels: "false"
            :                                ~~~~~~~warnings.0.notes.0
            :                                ~~~~~~~warnings.1.notes.0
            +             packages:
            +               - cuda-toolkit==13.0
            :                 ~~~~~~~~~~~~~~~~~~warnings.0.warning
            +               - cupy-cuda13x[ctk]
            :                 ~~~~~~~~~~~~~~~~~warnings.1.warning
            """,
            [
                {
                    "warning": 'package "cuda-toolkit" in specific dependency '
                    'set without use_cuda_wheels: "true"',
                    "notes": [
                        "place in a specific dependency set with "
                        'use_cuda_wheels: "true" instead',
                    ],
                },
                {
                    "warning": 'package "cupy-cuda13x[ctk]" in specific '
                    'dependency set without use_cuda_wheels: "true"',
                    "notes": [
                        "place in a specific dependency set with "
                        'use_cuda_wheels: "true" instead',
                    ],
                },
            ],
            id="specific-use-cuda-wheels-false",
        ),
        pytest.param(
            """\
            + dependencies:
            +   file_set:
            +     specific:
            +       - output_types: conda
            +         matrices:
            +           - matrix:
            +               use_cuda_wheels: "false"
            +             packages:
            +               - cuda-toolkit==13.0
            +               - cupy-cuda13x[ctk]
            """,
            [],
            id="specific-non-python-output",
        ),
        pytest.param(
            """\
            + dependencies:
            +   file_set:
            +     specific:
            +       - output_types: pyproject
            +         matrices:
            +           - matrix:
            +               use_cuda_wheels: "true"
            +             packages:
            +               - cuda-toolkit==13.0
            +               - cupy-cuda13x[ctk]
            """,
            [],
            id="specific-use-cuda-wheels-true",
        ),
        pytest.param(
            """\
            + dependencies:
            +   file_set:
            +     specific:
            +       - output_types: pyproject
            +         matrices:
            +           - matrix:
            +               use_cuda_wheels: "false"
            +             packages:
            +               - cupy-cuda13x
            +               - other-package
            """,
            [],
            id="specific-use-cuda-wheels-false-no-bad-packages",
        ),
        pytest.param(
            """\
            + dependencies:
            +   file_set:
            +     specific:
            +       - output_types: pyproject
            +         matrices:
            +           - matrix:
            :             ~~~~~~warnings.0.notes.0
            :             ~~~~~~warnings.1.notes.0
            +             packages:
            +               - cuda-toolkit==13.0
            :                 ~~~~~~~~~~~~~~~~~~warnings.0.warning
            +               - cupy-cuda13x[ctk]
            :                 ~~~~~~~~~~~~~~~~~warnings.1.warning
            """,
            [
                {
                    "warning": 'package "cuda-toolkit" in specific dependency '
                    'set without use_cuda_wheels: "true"',
                    "notes": [
                        "place in a specific dependency set with "
                        'use_cuda_wheels: "true" instead',
                    ],
                },
                {
                    "warning": 'package "cupy-cuda13x[ctk]" in specific '
                    'dependency set without use_cuda_wheels: "true"',
                    "notes": [
                        "place in a specific dependency set with "
                        'use_cuda_wheels: "true" instead',
                    ],
                },
            ],
            id="specific-no-use-cuda-wheels",
        ),
        pytest.param(
            """\
            + dependencies:
            +   file_set:
            +     specific:
            +       - output_types: pyproject
            +         matrices:
            +           - packages:
            +               - cuda-toolkit==13.0
            :                 ~~~~~~~~~~~~~~~~~~warnings.0.warning
            +               - cupy-cuda13x[ctk]
            :                 ~~~~~~~~~~~~~~~~~warnings.1.warning
            +             matrix:
            :             ~~~~~~warnings.0.notes.0
            :             ~~~~~~warnings.1.notes.0
            """,
            [
                {
                    "warning": 'package "cuda-toolkit" in specific dependency '
                    'set without use_cuda_wheels: "true"',
                    "notes": [
                        "place in a specific dependency set with "
                        'use_cuda_wheels: "true" instead',
                    ],
                },
                {
                    "warning": 'package "cupy-cuda13x[ctk]" in specific '
                    'dependency set without use_cuda_wheels: "true"',
                    "notes": [
                        "place in a specific dependency set with "
                        'use_cuda_wheels: "true" instead',
                    ],
                },
            ],
            id="specific-no-use-cuda-wheels-matrix-after-package",
        ),
        pytest.param(
            """\
            + dependencies:
            +   file_set:
            +     specific:
            +       - output_types: pyproject
            +         matrices:
            +           - packages:
            :             ~~~~~~~~warnings.0.notes.0
            :             ~~~~~~~~warnings.1.notes.0
            +               - cuda-toolkit==13.0
            :                 ~~~~~~~~~~~~~~~~~~warnings.0.warning
            +               - cupy-cuda13x[ctk]
            :                 ~~~~~~~~~~~~~~~~~warnings.1.warning
            """,
            [
                {
                    "warning": 'package "cuda-toolkit" in specific dependency '
                    'set without use_cuda_wheels: "true"',
                    "notes": [
                        "place in a specific dependency set with "
                        'use_cuda_wheels: "true" instead',
                    ],
                },
                {
                    "warning": 'package "cupy-cuda13x[ctk]" in specific '
                    'dependency set without use_cuda_wheels: "true"',
                    "notes": [
                        "place in a specific dependency set with "
                        'use_cuda_wheels: "true" instead',
                    ],
                },
            ],
            id="specific-no-matrix",
        ),
        pytest.param(
            """\
            + dependencies:
            +   file_set:
            +     common:
            :     ~~~~~~warnings.0.notes.0
            :     ~~~~~~warnings.1.notes.0
            :     ~~~~~~warnings.2.notes.0
            :     ~~~~~~warnings.3.notes.0
            +       - output_types: pyproject
            +         packages:
            +           - &cuda_toolkit cuda-toolkit==13.0
            :             ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~warnings.0.warning
            :             ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~warnings.2.warning
            :             ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~warnings.4.warning
            +           - &cupy_ctk cupy-cuda13x[ctk]
            :             ~~~~~~~~~~~~~~~~~~~~~~~~~~~warnings.1.warning
            :             ~~~~~~~~~~~~~~~~~~~~~~~~~~~warnings.3.warning
            :             ~~~~~~~~~~~~~~~~~~~~~~~~~~~warnings.5.warning
            +       - output_types: pyproject
            +         packages:
            +           - *cuda_toolkit
            +           - *cupy_ctk
            +     specific:
            +       - output_types: pyproject
            +         matrices:
            +           - matrix:
            +               use_cuda_wheels: "true"
            +             packages:
            +               - *cuda_toolkit
            +               - *cupy_ctk
            +           - matrix:
            +               use_cuda_wheels: "false"
            :                                ~~~~~~~warnings.4.notes.0
            :                                ~~~~~~~warnings.5.notes.0
            +             packages:
            +               - *cuda_toolkit
            +               - *cupy_ctk
            """,
            [
                {
                    "warning": 'package "cuda-toolkit" in common '
                    "dependency set",
                    "notes": [
                        "place in a specific dependency set with "
                        'use_cuda_wheels: "true" instead',
                    ],
                },
                {
                    "warning": 'package "cupy-cuda13x[ctk]" in common '
                    "dependency set",
                    "notes": [
                        "place in a specific dependency set with "
                        'use_cuda_wheels: "true" instead',
                    ],
                },
                {
                    "warning": 'package "cuda-toolkit" in common '
                    "dependency set",
                    "notes": [
                        "place in a specific dependency set with "
                        'use_cuda_wheels: "true" instead',
                    ],
                },
                {
                    "warning": 'package "cupy-cuda13x[ctk]" in common '
                    "dependency set",
                    "notes": [
                        "place in a specific dependency set with "
                        'use_cuda_wheels: "true" instead',
                    ],
                },
                {
                    "warning": 'package "cuda-toolkit" in specific '
                    "dependency set without "
                    'use_cuda_wheels: "true"',
                    "notes": [
                        "place in a specific dependency set with "
                        'use_cuda_wheels: "true" instead',
                    ],
                },
                {
                    "warning": 'package "cupy-cuda13x[ctk]" in specific '
                    "dependency set without "
                    'use_cuda_wheels: "true"',
                    "notes": [
                        "place in a specific dependency set with "
                        'use_cuda_wheels: "true" instead',
                    ],
                },
            ],
            id="anchors",
        ),
    ],
)
def test_check_use_cuda_wheels_integration(content, warnings):
    content, spans = parse_named_spans(content, dict)

    composed, anchors = load_with_anchors(content)

    args = Mock()
    linter = Linter("dependencies.yaml", content, "verify-dependencies")
    handler = UseCUDAWheelsHandler(linter, args)

    dependencies_yaml.traverse_root(handler, anchors, set(), composed)
    assert linter.warnings == zip_expected_warnings(
        spans.get("warnings", []), warnings
    )
