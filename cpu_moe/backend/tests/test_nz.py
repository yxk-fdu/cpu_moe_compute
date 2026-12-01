"""Run with CPU_MOE_BUILD on PYTHONPATH: python cpu_moe/backend/tests/test_nz.py."""
import ctypes as C
import unittest

from cpu_moe_compute import _kernels as ext


class NZPackageTest(unittest.TestCase):
    def test_only_nz_expert_is_exported(self):
        self.assertEqual([name for name in dir(ext.moe) if not name.startswith("_")], ["NZMOE"])

    def test_native_dispatch_and_reuse(self):
        config = ext.WorkerPoolConfig()
        config.subpool_count = 1
        config.subpool_numa_map = [0]
        config.subpool_thread_count = [1]
        config.subpool_cpus = [ext.available_worker_pool_cpus([0])[0][:1]]
        cpu = ext.CPUInfer(config)

        # Identity W_gate, W_up and W_down. MXFP4 nibble 2 with scale 127 is 1.
        dim = 64
        fields = []
        for rows in (2 * dim, dim):
            weights = (C.c_uint8 * (rows * dim // 2))()
            for row in range(rows):
                col = row % dim
                offset = (col // 32 * rows + row) * 16 + col % 32 // 2
                weights[offset] = 2 << (4 * (col % 2))
            fields.append(weights)
        for rows in (2 * dim, dim):
            fields.append((C.c_uint8 * (rows * dim // 32))(*([127] * (rows * dim // 32))))
        pointers = [[C.addressof(field)] for field in fields]
        moe = ext.moe.NZMOE(cpu.backend_, 0, dim, dim, 1, 2, pointers)
        self.assertEqual(moe.weight_pointers(), pointers)
        count = C.c_int(2)
        ids = (C.c_int64 * 2)(0, -1)
        scores = (C.c_float * 2)(1, 1)
        inputs = (C.c_uint16 * (2 * dim))(*([0x3f80] * (2 * dim)))
        outputs = (C.c_uint16 * (2 * dim))()
        args = (C.addressof(count), 1, *(C.addressof(a) for a in (ids, scores, inputs, outputs)), False)
        task = moe.forward_task(*args)
        self.assertEqual(task, moe.forward_task(*args))

        # Use the same versioned prefix and native handle as the Ascend poller.
        submit_t = C.PYFUNCTYPE(None, C.c_size_t, C.c_size_t, C.c_size_t)
        sync_t = C.PYFUNCTYPE(None, C.c_size_t)

        class DispatchPrefix(C.Structure):
            _fields_ = [("version", C.c_uint64), ("submit", submit_t), ("sync", sync_t)]

        get_pointer = C.pythonapi.PyCapsule_GetPointer
        get_pointer.argtypes = [C.py_object, C.c_char_p]
        get_pointer.restype = C.c_void_p
        capsule = ext.native_dispatch_api()
        api = DispatchPrefix.from_address(get_pointer(capsule, b"cpu_moe_compute.native_dispatch_api.v1"))
        self.assertEqual(api.version, 1)
        handle = ext.native_cpu_handle(cpu)
        for active, expected in ((0, 0x3f40), (-1, 0)):
            ids[0] = active
            api.submit(handle, *task)
            api.sync(handle)
            self.assertEqual(outputs[:dim], [expected] * dim)
            self.assertEqual(outputs[dim:], [0] * dim)


if __name__ == "__main__":
    unittest.main()
