# SPDX-License-Identifier: Apache-2.0
"""Public worker integration for the Ascend CPU MoE backend."""

from .runtime import CpuMoeRuntime, host_weight_allocator

__all__ = ["CpuMoeRuntime", "host_weight_allocator"]
