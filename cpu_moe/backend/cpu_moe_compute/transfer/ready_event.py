# SPDX-License-Identifier: Apache-2.0
"""Value flags shared by the NPU stream and the C++ dispatcher."""

import torch
import torch_npu

from cpu_moe_compute import _stream_wait


class NativeReadyEvent:
    """Owned device flag using one native protocol for reset, signal and wait."""

    def __init__(self):
        self._ops = _stream_wait
        self._flag = torch.zeros(32, dtype=torch.uint8, device="npu")

    @property
    def npu_event(self):
        return self._flag.data_ptr()

    def _write(self, value, stream):
        if stream is None:
            stream = torch_npu.npu.current_stream()
        self._ops.write_value(self.npu_event, value, stream.stream_id, stream.device_index, stream.device_type)

    def reset(self, stream=None):
        self._write(0, stream)

    def record(self, stream=None):
        self._write(1, stream)

    def wait(self, stream=None):
        if stream is None:
            stream = torch_npu.npu.current_stream()
        self._ops.wait_value(int(self.npu_event), stream.stream_id, stream.device_index, stream.device_type)
