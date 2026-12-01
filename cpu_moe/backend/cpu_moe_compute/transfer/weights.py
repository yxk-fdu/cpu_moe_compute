# SPDX-License-Identifier: Apache-2.0
class NativeWeightPlan:
    """One set of owners and physical addresses for both CPU execution and DMA."""

    def __init__(self, resident, prepared, num_experts, num_slots):
        # Native DMA retains raw destination addresses until its queue is drained.
        self.resident = resident
        self.num_experts = num_experts
        self.num_slots = num_slots
        self.fields = []
        nz = []
        for name, label in (
            ("w13_weight", "w13"),
            ("w2_weight", "w2"),
            ("w13_weight_scale", "w13_weight_scale"),
            ("w2_weight_scale", "w2_weight_scale"),
        ):
            raw = prepared[name]
            dst = resident[name]
            size = raw.expert_bytes
            storage = dst.untyped_storage()
            if dst.storage_offset() or storage.nbytes() < size * self.num_slots:
                raise ValueError(f"Invalid resident storage for {name}")
            sources = []
            views = []
            for expert in range(self.num_experts):
                chunk, row = raw.source_chunk(expert)
                source = chunk[row]
                sources.append(source)
                if name.endswith("_scale"):
                    sample = dst[0]
                    if size != sample.numel() or sample.element_size() != 1:
                        raise ValueError(f"Invalid native scale size for {name}")
                    # The NPU's final strided view indexes the same physical bytes.
                    source = source.as_strided(sample.shape, sample.stride())
                views.append(source)
            destinations = [storage.data_ptr() + i * size for i in range(self.num_slots)]
            self.fields.append((sources, destinations, (size,) * self.num_experts, label))
            nz.append(tuple(views))
        self.nz_fields = tuple(nz)

    def native_dma_table(self):
        return (
            [[s.data_ptr() for s in sources] for sources, _, _, _ in self.fields],
            [dst for _, dst, _, _ in self.fields],
            [sizes[0] for _, _, sizes, _ in self.fields],
            self.num_experts,
            self.num_slots,
        )
