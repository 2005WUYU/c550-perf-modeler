"""Bind returned aliases to the one physical buffer their producing operation writes."""

from ..schemas.kernel_schema import TensorContract


def covers_all_storage(view, owner):
    def dense(value):
        contiguous = 1
        for stride, size in sorted((st, n) for st, n in zip(value.strides, value.shape) if n > 1):
            if stride != contiguous:
                return False
            contiguous *= size
        return True

    return (
        view.numel() == owner.numel()
        and view.offset_bytes == owner.offset_bytes
        and dense(view)
        and dense(owner)
    )


def bind_returned_storage(ops, returns, output_contracts, tensors):
    """A slice/transpose may expose only part of a larger newly produced allocation."""
    returned = {}
    for public, value in zip(output_contracts, returns):
        returned.setdefault((value.producer_op_id, value.storage_origin), []).append((public, value))
    writes = {}
    for op in ops:
        for produced in op.outputs:
            key = (op.op_id, produced.storage_origin)
            views = returned.get(key, ())
            if not views:
                continue
            direct = next((view for _, view in views if view is produced), None)
            if direct is not None:
                name = direct.root_name
            else:
                name = produced.storage_origin
                if name not in tensors:
                    tensors[name] = TensorContract(
                        name,
                        produced.shape,
                        produced.dtype,
                        role="workspace",
                        alignment_bytes=produced.alignment_bytes,
                        physical_strides=produced.strides,
                    )
            if name in tensors:
                writes[id(produced)] = name
                for public, _ in views:
                    if public["name"] != name:
                        public["storage_owner"] = name
    return writes
