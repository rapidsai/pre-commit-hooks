# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import git
import pytest


@pytest.fixture
def git_repo(tmp_path):
    with git.Repo.init(tmp_path, initial_branch="main") as repo:
        with repo.config_writer() as w:
            w.set_value("user", "name", "RAPIDS Test Fixtures")
            w.set_value("user", "email", "testfixtures@rapids.ai")
        yield repo
