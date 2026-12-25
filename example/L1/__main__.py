# Copyright (c) 2026 QuAIR team
#
# Licensed under the Apache License, Version 2.0.
# SPDX-License-Identifier: Apache-2.0
# See LICENSE in the example directory for the full terms.

"""第 1 讲命令行入口。"""

from example.utils import run_cli

from . import MODULES

if __name__ == "__main__":
    raise SystemExit(run_cli("example.L1", MODULES))
