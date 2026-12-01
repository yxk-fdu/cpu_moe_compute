"""Compatibility imports for the 0928 vLLM-Ascend adapter."""

import sys

from cpu_moe_compute import _kernels as kt_kernel_ext

sys.modules[__name__ + ".kt_kernel_ext"] = kt_kernel_ext
__all__ = ["kt_kernel_ext"]
