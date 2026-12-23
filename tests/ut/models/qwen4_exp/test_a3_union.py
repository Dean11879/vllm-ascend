# SPDX-License-Identifier: Apache-2.0
"""CPU tests of the actual A3 Union planner and shared device indexing functions."""

import ctypes
import random
import runpy
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import torch

from tests.ut.ops.test_qsa_model_dispatch import _load_dispatch

ROOT = Path(__file__).resolve().parents[4]
run_union = runpy.run_path(str(ROOT / "vllm_ascend/models/qwen4_exp/a3_union.py"))["run_a3_union"]


def inputs():
    rows = 7
    q = torch.empty(rows, 16, 256, dtype=torch.bfloat16)
    kv = torch.empty(rows, 2, 256, dtype=torch.bfloat16)
    cache = torch.zeros(2, 2, 128, 256, dtype=torch.int8)
    layer = NS(
        indexer=NS(skip_topk=False, compress_ratio=4),
        fa_v=NS(scale=torch.ones(2, 256)),
        kv_cache=(cache, cache.clone(), torch.ones(2, 2, 128, 1)),
    )
    table = torch.tensor([[1], [0]], dtype=torch.int32)
    batch = NS(query_start=0, query_end=rows, query_starts=(0, 3, 7), request_indices=(0, 1))
    prepared = NS(seq_lens_cpu=torch.tensor([35, 128]), block_table=table)
    plan = NS(covered_rows=rows, decode_spans=(), union_batches=(batch,), prepared_union_batches=(prepared,))
    meta = NS(num_actual_tokens=rows, qsa_request_plan=plan, block_table=table, slot_mapping=torch.arange(rows))
    return (
        layer,
        meta,
        q,
        kv,
        kv,
        torch.zeros(rows, 515, dtype=torch.int32),
        torch.full((8, 16, 256), -1, dtype=q.dtype),
    )


class TestDispatch(unittest.TestCase):
    def test_fallback_before_cache_write(self):
        for reason in ("decode", "mixed", "gap", "too_long", "skip_topk", "other_shape"):
            with self.subTest(reason=reason):
                args = inputs()
                layer, meta = args[:2]
                plan = meta.qsa_request_plan
                if reason == "decode":
                    meta.qsa_request_plan = None
                elif reason == "mixed":
                    plan.decode_spans = ((3, 7),)
                elif reason == "gap":
                    plan.covered_rows = -1
                elif reason == "too_long":
                    plan.prepared_union_batches[0].seq_lens_cpu[1] = 129
                elif reason == "skip_topk":
                    layer.indexer.skip_topk = True
                else:
                    args = (*args[:2], args[2][:, :8], *args[3:])
                self.assertFalse(run_union(*args))
                self.assertTrue((args[-1] == -1).all())
                self.assertFalse(hasattr(meta, "_a3_union_scratch"))

    def test_model_updates_cache_and_exports_once(self):
        for enabled, mixed in ((False, False), (True, False), (True, True)):
            with self.subTest(enabled=enabled, mixed=mixed):
                self._check_model_path(enabled, mixed)

    def _check_model_path(self, enabled, mixed):
        state, meta, q, k, v, ids, output = inputs()
        if mixed:
            meta.qsa_request_plan.decode_spans = ((3, 7),)
        events = []
        side = NS(num_actual_tokens=7, token_to_req=None, logical_positions=None, seq_lens=None)
        fmt = NS(INT8_C8="int8", BF16="bf16")
        layer = _load_dispatch(
            "AscendQwen4ExpQSAAttention",
            {"_run_qsa"},
            object,
            get_forward_context=lambda: NS(attn_metadata={"main": meta, "raw": side}),
            _qsa_cache_is_bound=lambda cache: True,
            _qsa_cache_store_view=lambda tensor: tensor,
            _compact_qsa_indices=lambda layer, n: ids,
            layer_kv_format=lambda layer: fmt.INT8_C8,
            QSAKVCacheFormat=fmt,
            attention_transfer_window=nullcontext,
            wait_for_kv_layer_from_connector=lambda name: events.append("wait"),
            maybe_save_kv_layer_to_connector=lambda name, cache: events.append("save"),
            restore_oscar_output_=lambda layer, output: events.append("restore"),
            run_a3_union=run_union,
            logger=Mock(),
        )
        layer.kv_cache, layer.fa_v = state.kv_cache, state.fa_v
        layer.hisparse_cache, layer.layer_name, layer.topk_indices_buffer = None, "main", ids
        layer.indexer = Mock(
            return_value=(ids,),
            raw_key_cache=NS(prefix="raw"),
            output_width=515,
            skip_topk=False,
            compress_ratio=4,
        )
        layer.impl = NS(
            a3_union_enabled=enabled,
            do_kv_cache_update=lambda *a: events.append("store"),
            forward=lambda *a, **kw: events.append("stock"),
        )
        ops = NS(a3_union_prefill=lambda *a: events.append("fused"), a3_union_workspace_size=lambda *a: 128)
        with patch.object(torch.ops, "_C_ascend", ops):
            layer._run_qsa(q, torch.arange(7), q, k, v, output)
        path = ["fused", "fused"] if enabled and not mixed else ["store", "stock"]
        self.assertEqual(events, ["wait", *path, "restore", "save"])

    def test_two_requests_do_not_share_groups_or_pages(self):
        args = inputs()
        calls = []

        def op(q, k, v, ids, table, slots, vs, kc, vc, ks, out, work, length):
            calls.append((len(q), table.tolist(), slots.tolist(), length, work.data_ptr()))
            out.fill_(length)

        ops = NS(a3_union_prefill=op, a3_union_workspace_size=lambda rows, length: length * 4)
        with patch.object(torch.ops, "_C_ascend", ops):
            self.assertTrue(run_union(*args))
            self.assertTrue(run_union(*args))
        self.assertEqual([x[:-1] for x in calls], [(3, [1], [0, 1, 2], 35), (4, [0], [3, 4, 5, 6], 128)] * 2)
        self.assertEqual(len({x[-1] for x in calls}), 1)
        self.assertEqual(args[-1][:, 0, 0].tolist(), [35] * 3 + [128] * 4 + [0])


# Exercise the actual scatter, tail, descriptor and count helpers without CANN.
# CPU loops stand in for the device-only GatherMask and prefix operations.
# The NPU tests compare the actual vector output against a separate oracle.
_HARNESS = """
#include "layout.h"
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
extern "C" int _DllMainCRTStartup(void*,unsigned,void*) { return 1; }
#else
#define API extern "C"
#endif
using namespace a3union;
API int merge(uint16_t *marks, int *ids, uint32_t *pieces, uint16_t *masks, int live, int first) {
    constexpr int plane = MaxLength / Block + 1;  // includes the clamp sink
    for (int q = 0; q < live; ++q) {
        uint64_t pairs[Top / 2] = {};
        uint32_t full = (first + q) / Block;
        for (int j = 0; j < Top; ++j) {
            uint32_t b = ids[q * Width + j];
            pairs[j / 2] |= uint64_t(2 * (b < full ? b : full)) << (32 * (j % 2));
        }
        markRow(pairs, reinterpret_cast<uint8_t *>(marks + (q % 2) * plane) + q / 2, first + q, q);
    }
    int count = 0, desc = 0, prev = -2, offset = 0;
    uint32_t starts = 0;
    for (int b = 0; b < MaxLength / Block; ++b) {
        uint16_t flags = marks[b] | marks[b + plane];
        if (!flags) continue;
        if (count % PerTile == 0 || b % PerTile == 0 || b != prev + 1) {
            starts |= 1U << (count % PerTile);
            pieces[desc++] = (1U << 16) | b;
        } else {
            pieces[desc - 1] += 1U << 16;
        }
        masks[count++] = clipTail((flags >> 2) * 15, b * Block, first, live);
        if (count % PerTile == 0) {
            offset += countRuns(starts, PerTile);
            if (offset != desc) return -1;
            starts = 0;
        }
        prev = b;
    }
    if (count % PerTile && offset + countRuns(starts | (0xffffffffU << (count % PerTile)), count % PerTile) != desc)
        return -1;
    for (int j = 0; j < desc; ++j)
        pieces[j] = (runLength(pieces[j]) << 16) | firstBlock(pieces[j]);
    return count;
}
API int paired(int rows, int length) { return pairGroups(rows, length); }
API int scratch_left(int rows, int length) {
    Layout w(rows, length);
    using P = GroupLayout<true>;
    int end = P::banks(w) + Cores * Stages * P::Slot;
    return w.bytes - end;
}
API int offset(int token, int head) { return stripe(token, head); }
API int bytes(int rows, int length) { return Layout(rows, length).bytes; }
"""


class TestUnionIndex(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        directory = Path(cls.temp.name)
        src = directory / "index.cpp"
        src.write_text(_HARNESS, encoding="ascii")
        windows = sys.platform == "win32"
        lib = directory / ("index.dll" if windows else "index.so")
        if windows:
            compiler = shutil.which("zig")
            if not compiler:
                raise unittest.SkipTest("Windows host test needs zig c++")
            cmd = [compiler, "c++", "-target", "x86_64-windows-msvc", "-nostdlib", "-fno-exceptions", "-fno-rtti"]
        else:
            cmd = ["c++", "-fPIC"]
        subprocess.run(
            [*cmd, "-std=c++17", "-O2", "-shared", "-I", str(ROOT / "csrc/kernels/qsa_a3"), str(src), "-o", str(lib)],
            check=True,
        )
        cls.native = ctypes.CDLL(str(lib))
        if windows:
            import _ctypes

            cls.addClassCleanup(_ctypes.FreeLibrary, cls.native._handle)

    def verify(self, rows, first):
        ids = (ctypes.c_int32 * (515 * len(rows)))(*[-1] * (515 * len(rows)))
        expected = {}
        for q, selected in enumerate(rows):
            # Poison the three residual columns. The device must derive the tail from visibility.
            ids[q * 515 : (q + 1) * 515] = selected + [-1] * (512 - len(selected)) + [7, 8, 9]
            full, tail = divmod(first + q, 4)
            for b in set(selected):
                if 0 <= b < full:
                    expected[b] = expected.get(b, 0) | (15 << (4 * q))
            if tail:
                expected[full] = expected.get(full, 0) | ((2**tail - 1) << (4 * q))
        marks = (ctypes.c_uint16 * ((132096 // 4 + 1) * 2))()
        runs = (ctypes.c_uint32 * 2080)()
        masks = (ctypes.c_uint16 * 2080)()
        n = self.native.merge(marks, ids, runs, masks, len(rows), first)
        self.assertEqual(n, len(expected))
        flat = []
        for desc in runs:
            if len(flat) >= n:
                break
            size, start = divmod(desc, 1 << 16)
            self.assertGreater(size, 0)
            self.assertLessEqual(start % 32 + size, 32)
            self.assertLessEqual(len(flat) % 32 + size, 32)
            flat.extend(range(start, start + size))
        self.assertEqual(flat, sorted(expected))
        self.assertEqual(masks[:n], [expected[b] for b in flat])
        return runs, masks

    def test_tails_holes_and_shared_blocks(self):
        _, mask = self.verify([[3, -1, 6, 3], [8, 3]], 35)
        self.assertEqual(mask[:3], [0xFF, 0x0F, 0xF7])
        runs, _ = self.verify([[2, 3, 4, 5, 8, 9, 12]], 64)
        self.assertEqual(runs[:3], [4 << 16 | 2, 2 << 16 | 8, 1 << 16 | 12])
        runs, _ = self.verify([list(range(512))], 2050)
        self.assertEqual(runs[0], 32 << 16)  # A whole page fits in a single transfer.
        self.assertEqual(runs[1], 32 << 16 | 32)
        self.verify([[], [], [], []], 1)

    def test_clamp_sink_and_signed_index_boundary(self):
        dirty = [0, 32767, 32768, 33023, 33024, -1, -(2**31), 2**31 - 1] * 64
        self.verify([dirty] * 4, 132093)
        self.verify([[0, 0, 1, 2], [], [1, 9], [2, 9]], 5)

    def test_overlap_and_max_length(self):
        rng = random.Random(42)
        for first in (125, 2047, 4093, 16381, 131069, 132093):
            for size in range(1, 5):
                self.verify([[rng.randrange(-1, first // 4 + 3) for _ in range(512)] for _ in range(size)], first)
        self.verify([list(range(i * 512, (i + 1) * 512)) for i in range(4)], 131069)

    def test_pair_routing_and_shared_scratch(self):
        for rows, length in ((512, 512), (512, 2050), (520, 8191), (4096, 4096), (8192, 8192)):
            self.assertEqual(self.native.paired(rows, length), 1)
            self.assertGreaterEqual(self.native.scratch_left(rows, length), 0)
        for rows, length in ((504, 8192), (511, 8192), (513, 8192), (512, 8193), (4096, 131072)):
            self.assertEqual(self.native.paired(rows, length), 0)

    def test_paired_mask_planes(self):
        # Distinct masks and a shared block on either side of the packet boundary.
        _, first = self.verify([[0], [0], [1], [0, 1]], 2045)
        _, second = self.verify([[1], [1], [1], [0]], 2049)
        self.assertNotEqual(first[0], second[0])
        self.assertNotEqual(first[1], second[1])

    def test_stripes_and_scratch(self):
        offsets = {self.native.offset(t, h) + s * 4096 for t in range(256) for h in range(2) for s in range(16)}
        self.assertEqual(offsets, set(range(0, 256 * 2 * 512, 32)))
        self.assertGreater(self.native.bytes(4096, 131072), self.native.bytes(4096, 4096))
        self.assertLess(self.native.bytes(8192, 132096), 320 * 1024**2)
