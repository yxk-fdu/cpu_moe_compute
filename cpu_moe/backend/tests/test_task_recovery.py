# SPDX-License-Identifier: Apache-2.0
from unittest.mock import MagicMock, Mock

import pytest
import torch

from cpu_moe_compute.execution import expert_backend
from cpu_moe_compute.execution.expert_backend import CpuExpertBackend, CpuExpertConfig, _CpuExpertTask
from cpu_moe_compute.execution.layer import CpuExpertExecution


@pytest.fixture
def layer(monkeypatch):
    backend = CpuExpertBackend.__new__(CpuExpertBackend)
    backend.config = CpuExpertConfig(0, 2, 2, 1, 32)
    backend._in_flight = None
    execution = CpuExpertExecution.__new__(CpuExpertExecution)
    execution.layer_idx = 0
    execution.log2phy = torch.tensor([-1, 0])
    execution.prefetch = Mock()
    execution.backend = backend
    backend._host_transfer = execution
    events = Mock()
    execution.prefetch.submit.return_value = events.prefetch

    def submit(hidden, ids, weights):
        # Model one CPU expert returning 2*x. Exercise the real task and layer
        # boundaries with CPU tensors and observable device-stream waits.
        cpu_weight = torch.where(ids == 0, weights, 0).sum(1, keepdim=True)
        result = 2 * hidden * cpu_weight
        task = _CpuExpertTask(backend, hidden, events.stream, events.output, result, None, events, events.inputs)
        backend._in_flight = task
        return task

    monkeypatch.setattr(expert_backend, "_graph_capture_active", lambda: False)
    monkeypatch.setattr(backend, "_submit_host_eager", submit)
    return execution, events


def prepare(layer):
    hidden = torch.tensor([[4.0]], dtype=torch.bfloat16)
    return layer.prepare(hidden, torch.tensor([[0, 1]]), torch.tensor([[0.75, 0.25]]))


@pytest.mark.parametrize("failure", ["mapping", "weight_wait"])
def test_failed_prepare_fences_writes_and_next_step_runs(layer, monkeypatch, failure):
    execution, events = layer
    with monkeypatch.context() as patch:
        if failure == "mapping":
            mapping = MagicMock()
            mapping.numel.return_value = 2
            mapping.__getitem__.side_effect = RuntimeError("mapping")
            patch.setattr(execution, "log2phy", mapping)
        else:
            # Cleanup must retry the weight fence before releasing this layer.
            patch.setattr(events.ready, "wait", Mock(side_effect=[RuntimeError("weight_wait"), None]))
        with pytest.raises(RuntimeError, match=failure):
            prepare(execution)
        assert events.ready.wait.call_count == (1 if failure == "mapping" else 2)

    events.stream.wait_event.assert_called_once_with(events.inputs)
    events.output.wait.assert_called_once_with(events.stream)
    assert events.prefetch.wait.call_count == (failure == "mapping")
    slots, scores, task = prepare(execution)
    assert slots.tolist() == [[0, 0]]
    assert scores.tolist() == [[0, 0.25]]
    # The resident expert returns x. The mixed step must recover the CPU part.
    torch.testing.assert_close(task.wait() + 4 * scores.sum(), torch.tensor([[7.0]]))
    assert execution.backend._in_flight is None


@pytest.mark.parametrize("fence", ["ready", "output", "prefetch"])
def test_failed_fence_blocks_unsafe_reuse(layer, fence):
    execution, events = layer
    failed_wait = getattr(events, fence).wait
    failed_wait.side_effect = RuntimeError(f"failed {fence}")
    with pytest.raises(RuntimeError, match=f"failed {fence}"):
        prepare(execution)[2].wait()
    calls = failed_wait.call_count
    with pytest.raises(RuntimeError, match="cannot reuse") as error:
        prepare(execution)
    assert str(error.value.__cause__) == f"failed {fence}"
    assert failed_wait.call_count == calls


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_submit_rejects_non_bf16_before_publication(layer, dtype):
    execution, _ = layer
    with pytest.raises(TypeError, match="requires BF16 hidden states"):
        execution.backend.submit(
            layer_idx=0,
            hidden_states=torch.ones(1, 1, dtype=dtype),
            topk_ids=torch.tensor([[0, 1]]),
            topk_weights=torch.tensor([[0.75, 0.25]]),
        )
    assert execution.backend._in_flight is None
