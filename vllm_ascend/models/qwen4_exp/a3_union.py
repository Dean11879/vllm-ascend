# SPDX-License-Identifier: Apache-2.0
"""Experimental A3 INT8 Union for the dedicated QSA prefill producer."""

import torch


def _spans(plan, rows: int, columns: int):
    """Use CPU plan boundaries. Never group across requests, even for partial groups."""
    if (
        not plan
        or plan.covered_rows != rows
        or plan.decode_spans
        or len(plan.union_batches) != 1
        or len(plan.prepared_union_batches) != 1
    ):
        return ()
    batch = plan.union_batches[0]
    prepared = plan.prepared_union_batches[0]
    lengths = prepared.seq_lens_cpu.tolist()
    if (
        len(batch.query_starts) != len(lengths) + 1
        or not lengths
        or batch.query_starts[0] != 0
        or batch.query_starts[-1] != rows
        or prepared.block_table.shape[0] < len(lengths)
    ):
        return ()
    if len(lengths) != len(batch.request_indices) or batch.query_start != 0 or batch.query_end != rows:
        return ()
    spans = []
    for i, total in enumerate(lengths):
        start, end = batch.query_starts[i : i + 2]
        if not 0 < end - start <= min(8192, total) or total > min(columns * 128, 132096):
            return ()
        spans.append((start, end, total))
    return spans


def run_a3_union(layer, metadata, query, key, value, indices, output) -> bool:
    """Submit the complete cache write + attention transaction or leave all tensors untouched."""
    plan = getattr(metadata, "qsa_request_plan", None)
    if plan is None or layer.indexer.skip_topk or layer.indexer.compress_ratio != 4:
        return False
    n = metadata.num_actual_tokens
    cache = layer.kv_cache
    if len(cache) != 3 or indices.shape != (n, 515) or indices.dtype != torch.int32:
        return False
    kc, vc, ks = cache
    if (
        query.shape[1:] != (16, 256)
        or output.shape[1:] != (16, 256)
        or key.shape[1:] != (2, 256)
        or key.shape != value.shape
        or any(x.dtype != torch.bfloat16 or x.shape[0] < n for x in (query, key, value, output))
        or kc.shape[1:] not in ((2, 128, 256), (128, 2, 256))
        or metadata.slot_mapping.numel() < n
        or not output.is_contiguous()
    ):
        return False
    # Resolve lengths once per prepared step. The workspace never owns cache bindings.
    saved = getattr(metadata, "_a3_union_plan", None)
    if saved is not None and saved[0] is plan:
        spans = saved[1]
    else:
        spans = _spans(plan, n, metadata.block_table.shape[1])
    if not spans:
        return False
    ops = torch.ops._C_ascend
    if not hasattr(ops, "a3_union_prefill") or not hasattr(ops, "a3_union_workspace_size"):
        raise RuntimeError("A3 Union was enabled but the A3 AscendC extension has not been built")
    table = plan.prepared_union_batches[0].block_table
    # Owned by this step, reused in stream order across all layers and requests.
    # The canonical cache remains available to the transfer connector.
    if saved is not None and saved[0] is plan:
        required = saved[2]
    else:
        required = max(ops.a3_union_workspace_size(end - start, total) for start, end, total in spans)
        metadata._a3_union_plan = (plan, spans, required)
    work = getattr(metadata, "_a3_union_scratch", None)
    if work is None or work.device != query.device or work.numel() < required:
        work = torch.empty(required, dtype=torch.uint8, device=query.device)
        metadata._a3_union_scratch = work
    for i, (start, end, total) in enumerate(spans):
        rows = slice(start, end)
        ops.a3_union_prefill(
            query[rows].contiguous(),
            key[rows].contiguous(),
            value[rows].contiguous(),
            indices[rows].contiguous(),
            table[i].to(dtype=torch.int32).contiguous(),
            metadata.slot_mapping[rows].to(dtype=torch.int64).contiguous(),
            layer.fa_v.scale,
            kc,
            vc,
            ks,
            output[rows],
            work,
            total,
        )
    output[n:].zero_()
    return True


def a3_union_enabled() -> bool:
    # Resolve once at worker initialization. Avoid loading the NPU runtime in CPU test imports.
    from vllm_ascend import envs

    if not envs.VLLM_ASCEND_ENABLE_OPTIMIZED_UNION_C8:
        return False
    from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile

    return get_current_hardware_profile().supports(HardwareCapability.QSA_INT8_UNION_PREFILL)
