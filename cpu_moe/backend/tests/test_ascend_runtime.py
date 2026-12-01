# SPDX-License-Identifier: Apache-2.0
from unittest.mock import Mock

import pytest
import torch
from cpu_moe_compute.execution.layer import CpuExpertExecution
from cpu_moe_compute.transfer.weights import NativeWeightPlan


class Prepared:
    def __init__(self, data, expert_bytes, extra_data):
        self.data = data
        self.expert_bytes = expert_bytes
        self.extra_data = extra_data

    def source_chunk(self, expert):
        chunk, row = divmod(expert, self.data.shape[0])
        return (self.data, *self.extra_data)[chunk], row


def test_chunked_weight_owners_and_scale_views():
    prepared, resident = {}, {}
    for name in ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale"):
        first = torch.arange(48, dtype=torch.uint8).view(2, 24)
        last = torch.arange(24, dtype=torch.uint8).view(1, 24)
        prepared[name] = Prepared(first, 24, (last,))
        target = first.clone()
        if name.endswith("_scale"):
            target = target.view(2, 3, 4, 2).transpose(1, 2)
        resident[name] = target
    plan = NativeWeightPlan(resident, prepared, 3, 2)
    sources, slots, lengths, experts, capacity = plan.native_dma_table()
    assert (experts, capacity, lengths) == (3, 2, [24] * 4)
    for index, (name, field) in enumerate(prepared.items()):
        assert sources[index] == [field.data[0].data_ptr(), field.data[1].data_ptr(), field.extra_data[0].data_ptr()]
        assert sources[index] == [view.data_ptr() for view in plan.nz_fields[index]]
        assert slots[index] == [resident[name].data_ptr(), resident[name].data_ptr() + 24]
        if name.endswith("_scale"):
            sample = plan.nz_fields[index][1]
            assert sample.stride() == resident[name][0].stride()
            torch.testing.assert_close(sample, field.data[1].view(3, 4, 2).transpose(0, 1))


@pytest.mark.parametrize("rows", [1, 8])
def test_route_split_uses_mapping_published_after_dma(rows):
    execution = CpuExpertExecution.__new__(CpuExpertExecution)
    execution.prefetch = None
    execution.layer_idx = 0
    execution.log2phy = torch.tensor([0, 1, -1, -1])
    execution.backend = Mock()
    task = execution.backend.submit.return_value
    task.wait_for_weights.side_effect = lambda: execution.log2phy.copy_(torch.tensor([-1, 1, 0, -1]))
    ids = torch.tensor([[0, 1, 2, 3, -1, 4]], dtype=torch.int32).expand(rows, -1)
    weights = torch.tensor([[0.3, 0.2, 0.1, 0.0, 0.0, 0.0]]).expand(rows, -1)
    slots, scores, actual_task = execution.prepare(torch.zeros(rows, 64), ids, weights)
    assert actual_task is task
    assert slots.tolist() == [[0, 1, 0, 0, 0, 0]] * rows
    torch.testing.assert_close(scores, weights * torch.tensor([0.0, 1.0, 1.0, 0.0, 0.0, 0.0]))
    submitted = execution.backend.submit.call_args.kwargs
    assert submitted["topk_ids"].tolist() == [[0, 1, 2, -1, -1, -1]] * rows
    assert submitted["topk_weights"] is weights


def test_lrc_only_observes_demand():
    from types import SimpleNamespace

    from cpu_moe_compute import _dispatch
    from cpu_moe_compute.runtime import CpuMoeRuntime

    runtime = CpuMoeRuntime.__new__(CpuMoeRuntime)
    runtime.config = SimpleNamespace(lrc_enabled=False, prefetch_enabled=False)
    assert runtime.new_policy(4) is None
    assert runtime.link_prefetch(None, None, None, None) is None
    runtime.config.lrc_enabled = True
    policy = runtime.new_policy(4)
    planner = _dispatch.NativeHostPlanner(4, 2, 0, 1, 2, 1, policy, [0.0] * 4)
    mapping = [0, 1, -1, -1]
    planner.plan_prefetch([[2]], [[1.0]], mapping, 1)
    assert policy.step(0) == 0
    planner.plan([[1]], [[1.0]], mapping)
    assert policy.step(0) == 1


def test_predictor_forwards_hash_ids_and_uses_target_router():
    from cpu_moe_compute.policy.prefetch import NextRouter

    gate, select = Mock(), Mock()
    predict = NextRouter(gate, select)
    tokens = torch.tensor([3, 7])
    hidden = torch.ones(2, 32)
    predict.remember_input_ids(None, (hidden,), {"input_ids": tokens})
    assert predict(hidden) is select.return_value
    select.assert_called_once_with(hidden_states=hidden, router_logits=gate.return_value, input_ids=tokens)


def test_diagnostics_flush_and_reopen(tmp_path):
    import json

    from cpu_moe_compute import _kernels as ext

    previous = ext.lifecycle_enabled()
    try:
        for index in range(2):
            path = tmp_path / f"trace-{index}.jsonl"
            assert ext.start_compute_trace(str(path))
            try:
                ext.set_lifecycle_enabled(True)
                task = ext.lifecycle_begin(3)
            finally:
                ext.set_lifecycle_enabled(previous)
                ext.stop_compute_trace()
            records = [json.loads(line) for line in path.read_text().splitlines()]
            assert any(row.get("task_id") == task and row.get("layer") == 3 for row in records)
            assert records[-1]["dropped"] == 0
    finally:
        ext.set_lifecycle_enabled(previous)


def test_prefetch_sites_reuse_eager_and_keep_separate_capture_counters(monkeypatch):
    from types import SimpleNamespace

    from cpu_moe_compute.policy.prefetch import NextLayerPrefetch

    prefetch = NextLayerPrefetch.__new__(NextLayerPrefetch)
    prefetch.eager = None
    prefetch.max_rows = 8
    prefetch.graph_sites = 0
    prefetch.device_flags = torch.zeros((3, 16), dtype=torch.int32)
    prefetch.predict = lambda hidden: (torch.ones(2, 1), torch.tensor([[2], [3]]))
    site = Mock()
    prefetch.new_site = Mock(return_value=site)
    npu = SimpleNamespace(is_current_stream_capturing=Mock(side_effect=[False, True, True, False, True]))
    monkeypatch.setattr(torch, "npu", npu, raising=False)
    for _ in range(4):
        prefetch.submit(None, torch.tensor([True, False]))
    assert [call.args for call in prefetch.new_site.call_args_list] == [(8, 1, 0), (2, 1, 1), (2, 1, 2)]
    assert site.publish.call_args.args[0].tolist() == [[2], [-1]]
    with pytest.raises(RuntimeError, match="capacity"):
        prefetch.submit(None, torch.tensor([True, True]))


def test_0928_compatibility_shares_native_module_and_buffers():
    from cpu_moe_compute import _kernels
    from cpu_moe_compute.execution.buffers import ExpertBuffers
    from cpu_moe_compute.execution.nz_experts import NZMoEWrapper
    from kt_kernel import kt_kernel_ext
    from kt_kernel.experts_base import KExpertsCPUBuffer
    from kt_kernel.utils.nz_mxfp4 import NZMoEWrapper as LegacyWrapper

    assert kt_kernel_ext is _kernels
    assert KExpertsCPUBuffer is ExpertBuffers
    assert LegacyWrapper is NZMoEWrapper


def test_dispatch_trace_closes_cpu_and_dma_logs(tmp_path):
    import json

    from cpu_moe_compute import _kernels
    from cpu_moe_compute.diagnostics.trace import DispatchTrace

    engine = Mock()
    engine.dma_timings.return_value = [{"channel": 1}, {"written": 1}]
    previous = _kernels.lifecycle_enabled()
    trace = DispatchTrace(engine, tmp_path)
    try:
        assert _kernels.lifecycle_enabled()
        _kernels.lifecycle_begin(1)
    finally:
        trace.close()
    assert _kernels.lifecycle_enabled() == previous
    assert [call.args for call in engine.set_dma_capture.call_args_list] == [(True,), (False,)]
    (dma_file,) = tmp_path.glob("cpu_native_dma_submit_*.jsonl")
    rows = [json.loads(line) for line in dma_file.read_text().splitlines()]
    assert [row["event"] for row in rows] == ["cpu_moe.native_dma_submit", "cpu_moe.native_dma_flush"]
    assert rows[0]["reference_mono_ns"] == rows[1]["reference_mono_ns"]
