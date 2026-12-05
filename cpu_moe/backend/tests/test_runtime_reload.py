# SPDX-License-Identifier: Apache-2.0
import importlib.util
import sys
import threading
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
import torch

import cpu_moe_compute
from cpu_moe_compute import runtime
from cpu_moe_compute.execution.buffers import ExpertBuffers
from cpu_moe_compute.execution.expert_backend import CpuExpertBackend
from cpu_moe_compute.execution.nz_experts import NZMoEWrapper
from cpu_moe_compute.transfer import mapped_combine


@pytest.fixture
def worker_environment(monkeypatch):
    if importlib.util.find_spec("torch_npu") is None:
        monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace())
    from cpu_moe_compute.dispatch import poll_submission

    npu = SimpleNamespace(SyncLaunchStream=Mock(), synchronize=Mock(), device=lambda _: nullcontext())
    monkeypatch.setattr(torch, "npu", npu, raising=False)
    monkeypatch.setattr(cpu_moe_compute, "_dispatch", Mock(), raising=False)
    kernels = SimpleNamespace(WorkerPoolConfig=SimpleNamespace, CPUInfer=lambda config: config)
    monkeypatch.setattr(cpu_moe_compute, "_kernels", kernels, raising=False)
    monkeypatch.setattr(runtime, "affinity_for_device", Mock())
    return poll_submission


def make_worker(poll_submission):
    worker = poll_submission.NativePollWorker.__new__(poll_submission.NativePollWorker)
    worker.device = 0
    worker.engine = Mock()
    worker.engine.stats.return_value = (1, 1)
    worker._close_lock = threading.Lock()
    worker._closed = False
    worker._dma_layers = {}
    worker.channels = []
    worker.trace = None
    return worker


def capture(model, threads, hidden, top_k):
    backend = CpuExpertBackend.__new__(CpuExpertBackend)
    backend.config = SimpleNamespace(top_k=top_k)
    backend._graph_tasks = []
    backend._wrapper = NZMoEWrapper.__new__(NZMoEWrapper)
    model.layers.append(SimpleNamespace(backend=backend))
    pool = backend._wrapper._get_cpu_infer(threads, 1)
    backend._pin_graph_batch_size(torch.empty(1, hidden, dtype=torch.bfloat16))
    return pool


def test_close_releases_captured_storage_and_allows_reconfiguration(worker_environment, monkeypatch):
    poll = worker_environment
    first = runtime.CpuMoeRuntime(object(), 0, 0)
    try:
        old_pool = capture(first, threads=1, hidden=64, top_k=2)
        assert old_pool.subpool_thread_count == [1]
        old_buffer = torch.empty(1, 64)
        ExpertBuffers.capture_buffers[1] = (old_buffer,)
        ExpertBuffers.temp_bs, ExpertBuffers.temp_buffer = 1, (old_buffer,)
        worker = make_worker(poll)
        teardown = Mock()
        teardown.attach_mock(torch.npu.synchronize, "sync")
        teardown.attach_mock(worker.engine.close, "close")
        monkeypatch.setattr(poll, "_WORKER", worker)
        mapping = mapped_combine._MappedCombineRuntime.__new__(mapped_combine._MappedCombineRuntime)
        mapping.lock = threading.Lock()
        key = (old_buffer.data_ptr(), old_buffer.untyped_storage().nbytes())
        mapping.registrations = {key: (123, old_buffer.untyped_storage())}
        mapping.graph_results = {(old_buffer.shape, 0): old_buffer}

        def unregister(pointer):
            assert teardown.mock_calls == [call.sync(0), call.close(), call.sync(0)]
            assert pointer == old_buffer.data_ptr()
            assert ExpertBuffers.capture_buffers[1][0] is old_buffer
            return 0

        mapping.acl = SimpleNamespace(aclrtHostUnregister=Mock(side_effect=unregister))
        monkeypatch.setitem(mapped_combine._runtimes, 0, mapping)
        with pytest.raises(RuntimeError, match="existing CPU MoE runtime"):
            runtime.CpuMoeRuntime(object(), 0, 0)
    finally:
        first.close()
    assert poll._WORKER is None
    assert ExpertBuffers.capture_buffers == {} and ExpertBuffers.temp_buffer == ()
    assert not mapping.registrations and not mapping.graph_results
    mapping.acl.aclrtHostUnregister.assert_called_once()

    second = runtime.CpuMoeRuntime(object(), 0, 0)
    try:
        first.close()  # A repeated close cannot retire the next model's worker.
        new_pool = capture(second, threads=2, hidden=128, top_k=4)
        assert new_pool is not old_pool and new_pool.subpool_thread_count == [2]
    finally:
        second.close()


def test_close_after_first_layer_initialization_fails(worker_environment, monkeypatch):
    monkeypatch.setattr(runtime, "NativeWeightPlan", Mock())

    def fail_after_pool_creation(*args):
        NZMoEWrapper._get_cpu_infer(1, 1)
        raise ValueError("invalid first layer")

    monkeypatch.setattr(runtime, "CpuExpertExecution", fail_after_pool_creation)
    first = runtime.CpuMoeRuntime(object(), 0, 0)
    try:
        with pytest.raises(ValueError, match="invalid first layer"):
            first.add_layer(
                resident={},
                prepared={},
                num_experts=4,
                num_slots=2,
                mapping=None,
                top_k=2,
                hidden_size=64,
                intermediate_size=64,
            )
        assert not first.layers and worker_environment._WORKER is None
    finally:
        first.close()
    second = runtime.CpuMoeRuntime(object(), 0, 0)
    try:
        assert capture(second, threads=2, hidden=128, top_k=2).subpool_thread_count == [2]
    finally:
        second.close()


def test_failed_unregister_retains_storage_for_retry(worker_environment, monkeypatch):
    mapping = mapped_combine._MappedCombineRuntime.__new__(mapped_combine._MappedCombineRuntime)
    mapping.lock = threading.Lock()
    mapping.registrations = {(1, 32): (101, object()), (2, 32): (102, object())}
    mapping.graph_results = {0: object()}
    mapping.acl = SimpleNamespace(aclrtHostUnregister=Mock(side_effect=[0, 1, 0]))
    monkeypatch.setitem(mapped_combine._runtimes, 0, mapping)
    with pytest.raises(RuntimeError, match="unregistration failed"):
        mapped_combine.close_mapped_results(0)
    assert list(mapping.registrations) == [(2, 32)]
    assert mapped_combine._runtimes[0] is mapping and mapping.graph_results
    mapped_combine.close_mapped_results(0)
    assert not mapping.registrations and not mapping.graph_results
    assert 0 not in mapped_combine._runtimes
