"""Collect CPU task and DMA traces for a single native dispatcher."""

import json
import os
import time
from pathlib import Path

from cpu_moe_compute import _kernels


class DispatchTrace:
    def __init__(self, engine, directory):
        self.engine = engine
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.previous_lifecycle = _kernels.lifecycle_enabled()
        self.owns_compute_trace = _kernels.start_compute_trace(str(self.directory / f"cpu_compute_{os.getpid()}.jsonl"))
        self.clock = {"reference_mono_ns": time.monotonic_ns(), "wall_ns": time.time_ns()}
        self.engine.set_dma_capture(True)
        _kernels.set_lifecycle_enabled(True)

    def close(self):
        _kernels.set_lifecycle_enabled(self.previous_lifecycle)
        if self.owns_compute_trace:
            _kernels.stop_compute_trace()
        self.engine.set_dma_capture(False)
        path = self.directory / f"cpu_native_dma_submit_{os.getpid()}.jsonl"
        with path.open("a") as output:
            for record in self.engine.dma_timings():
                record["event"] = "cpu_moe.native_dma_submit" if "channel" in record else "cpu_moe.native_dma_flush"
                record["pid"] = os.getpid()
                record.update(self.clock)
                output.write(json.dumps(record, separators=(",", ":")) + "\n")
