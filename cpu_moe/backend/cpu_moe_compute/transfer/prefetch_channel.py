# SPDX-License-Identifier: Apache-2.0
"""Pinned buffers and DMA notifications for a predicted transfer."""

import torch


class PrefetchSite:
    def __init__(self, target, rows, top_k, cap, device_flag, host_flag):
        from cpu_moe_compute.dispatch.poll_submission import _WORKER
        from cpu_moe_compute.transfer.ready_event import NativeReadyEvent

        self.target = target
        self.ready = NativeReadyEvent()
        self.ids = torch.empty((rows, top_k), dtype=torch.int32, pin_memory=True)
        self.weights = torch.empty_like(self.ids, dtype=torch.float32, pin_memory=True)
        self.mapping = torch.empty_like(target.log2phy, device="cpu", pin_memory=True)
        self.device_flag = device_flag
        self.host_flag = host_flag
        _WORKER.register_prefetch(self, cap)

    def publish(self, ids, weights):
        stream = torch.npu.current_stream()
        self.ready.reset(stream)
        # Write all rows by ordered D2H, including inactive rows in the reusable eager channel.
        rows = self.ids.size(0) - ids.size(0)
        if rows:
            ids = torch.nn.functional.pad(ids, (0, 0, 0, rows), value=-1)
            weights = torch.nn.functional.pad(weights, (0, 0, 0, rows))
        self.ids.copy_(ids.int(), non_blocking=True)
        self.weights.copy_(weights.float(), non_blocking=True)
        self.mapping.copy_(self.target.log2phy, non_blocking=True)
        self.device_flag.add_(1)
        self.host_flag.copy_(self.device_flag, non_blocking=True)
        return self.ready
