# SPDX-License-Identifier: Apache-2.0
"""Predict next-layer traffic; only real demand updates LRC and determines execution."""

import torch


class NextRouter:
    """Use the target layer's upstream router with the preceding layer's activations."""

    def __init__(self, gate, router):
        self.gate = gate
        self.select = router
        self.input_ids = None

    def remember_input_ids(self, module, args, kwargs):
        self.input_ids = kwargs.get("input_ids") if len(args) < 2 else args[1]

    def __call__(self, hidden):
        return self.select(hidden_states=hidden, router_logits=self.gate(hidden), input_ids=self.input_ids)


class PrefetchSite:
    def __init__(self, target, rows, top_k, cap, device_flag, host_flag):
        from .cpu_backend.poll_submission import _WORKER
        from .cpu_backend.ready_event import NativeReadyEvent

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


class NextLayerPrefetch:
    def __init__(self, target, predict, cap, max_rows):
        self.target = target
        self.predict = predict
        self.cap = cap
        self.max_rows = max_rows
        from .cpu_backend.poll_submission import _GRAPH_SLOTS

        # A zeros() recorded during capture would reset a channel to generation 1
        # on every replay. Allocate counters once, before any graph is recorded.
        shape = (_GRAPH_SLOTS + 1, 16)
        self.device_flags = torch.zeros(shape, dtype=torch.int32, device=target.log2phy.device)
        self.host_flags = torch.zeros(shape, dtype=torch.int32, pin_memory=True)
        self.graph_sites = 0
        self.eager = None

    def new_site(self, rows, top_k, slot):
        return PrefetchSite(self.target, rows, top_k, self.cap, self.device_flags[slot, :1], self.host_flags[slot, :1])

    def submit(self, hidden, valid_rows):
        weights, ids = self.predict(hidden)
        ids = torch.where(valid_rows[:, None] & (weights != 0), ids, -1)
        if torch.npu.is_current_stream_capturing():
            # The worker owns this site's buffers until its graph has retired.
            if self.graph_sites + 1 >= self.device_flags.size(0):
                raise RuntimeError("CPU MoE prefetch graph registration capacity exceeded")
            self.graph_sites += 1
            site = self.new_site(ids.size(0), ids.size(1), self.graph_sites)
        else:
            if self.eager is None:
                self.eager = self.new_site(self.max_rows, ids.size(1), 0)
            site = self.eager
        return site.publish(ids, weights)
