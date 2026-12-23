// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace a3union {
using namespace AscendC;
constexpr int ScoreReady = 0, ProbReady = Stages, ValueReady = 2 * Stages;
// Per GM slot: [QK0, PV0, QK1, PV1, P0, P1]. QK and PV use INT32, P uses INT8.
// Each AIV loads QK(t) and PV(t - Stages) as one contiguous slice in steady state.

// AIC. L1 keeps Q resident across the entire group and prefetches K/V into an L1 ring.
// V is transposed into L0B by MTE1, never materialized transposed in GM.
template<bool Paired>
class Cube {
    using Shape = GroupLayout<Paired>;
    static constexpr int M = Shape::Matrix;
    static constexpr int Bank = Shape::Slot;
    static constexpr int PartElements = Shape::Slice;
    static constexpr int PVOffset = (M / 2) * Tile * sizeof(int32_t);
    static constexpr int POffset = 2 * PartElements * sizeof(int32_t);
    static_assert(POffset + M * Tile == Bank);
    static constexpr int Lead = Stages - 1;
    static constexpr int Ahead = Stages + 1;
    static_assert(Stages == 3, "Three GM slots, four KV slots in L1");
    TBuf<TPosition::A1> l1;
    TBuf<TPosition::A2> a;
    TBuf<TPosition::B2> b;
    TBuf<TPosition::CO1> c;
    event_t kRead, vRead, scoreStored, valueStored, pRead;

    __aicore__ inline void loadKV(LocalTensor<int8_t> dst, GM_ADDR work, GM_ADDR meta, int head, int t, int &desc)
    {
        auto descriptors = global<uint32_t>(meta);
        int countRuns = global<uint8_t>(meta + CountsOffset).GetValue(t);
        int i = 0;
        for (int r = 0; r < countRuns; ++r) {
            uint32_t run = descriptors.GetValue(desc + r);
            int start = firstBlock(run) * Block;
            int count = runLength(run) * Block;
            // One 2D copy for all eight K stripes and all eight V stripes.
            DataCopyParams copy{16, static_cast<uint16_t>(count), static_cast<uint16_t>(Page - count),
                                static_cast<uint16_t>(Tile - count)};
            DataCopy(dst[i * Block * 32], global<int8_t>(work)[stripe(start, head)], copy);
            i += count / Block;
        }
        desc += countRuns;
        SetFlag<HardEvent::MTE2_MTE1>(t % Ahead);
    }

    template<bool IsPV>
    __aicore__ inline void mm(LocalTensor<int8_t> lhs, LocalTensor<int8_t> rhs, GM_ADDR dst, bool first = false)
    {
        constexpr int K = IsPV ? Tile : Dim;
        constexpr int N = IsPV ? Dim : Tile;
        auto left = a.Get<int8_t>()[IsPV ? M * Dim : 0];
        auto right = b.Get<int8_t>()[IsPV ? Tile * Dim : 0];
        auto result = c.Get<int32_t>()[IsPV ? M * Tile : 0];
        if (!first) WaitFlag<HardEvent::M_MTE1>(IsPV ? vRead : kRead);
        LoadData2DParams ld{};
        ld.srcStride = 1;
        ld.repeatTimes = M / 16;
        ld.dstGap = K / 32 - 1;
        if (IsPV || first) {
            for (int s = 0; s < K / 32; ++s)
                LoadData(left[s * 512], lhs[s * M * 32], ld);
        }
        if constexpr (IsPV) {
            LoadData2dTransposeParams tr{};
            tr.srcStride = 1;
            tr.dstGap = N / 16 - 1;
            tr.dstFracGap = 0;
            tr.repeatTimes = K / 32;
            for (int s = 0; s < N / 32; ++s)
                LoadDataWithTranspose(right[s * 1024], rhs[s * K * 32], tr);
        } else {
            ld.repeatTimes = N * K / 512;
            ld.dstGap = 0;
            LoadData(right, rhs, ld);
        }
        if constexpr (IsPV) SetFlag<HardEvent::MTE1_MTE2>(pRead);
        fence<HardEvent::MTE1_M>();
        MmadParams p{};
        p.m = M;
        p.n = N;
        p.k = K;
        p.cmatrixInitVal = true;
        if (!first) WaitFlag<HardEvent::FIX_M>(IsPV ? valueStored : scoreStored);
        Mmad(result, left, right, p);
        fence<HardEvent::M_FIX>();
        FixpipeParamsV220 f{};
        f.mSize = M / 2;
        f.nSize = N;
        f.srcStride = M;
        f.dstStride = N;
        // L0C strides are in 16x16 INT32 fractals, GM strides in elements.
        f.ndNum = 2;
        f.srcNdStride = M / 32;
        f.dstNdStride = PartElements;
        Fixpipe(global<int32_t>(dst), result, f);
        // QK and PV own disjoint L0 banks. Only a new use of the same
        // bank must wait for the preceding matrix read and Fixpipe write.
        SetFlag<HardEvent::M_MTE1>(IsPV ? vRead : kRead);
        SetFlag<HardEvent::FIX_M>(IsPV ? valueStored : scoreStored);
    }

public:
    __aicore__ inline void init(TPipe &pipe)
    {
        pipe.InitBuffer(l1, M * Dim + M * Tile + 2 * Ahead * Tile * Dim);
        pipe.InitBuffer(a, M * (Dim + Tile));
        pipe.InitBuffer(b, 2 * Tile * Dim);
        pipe.InitBuffer(c, M * (Tile + Dim) * 4);
        // On V220, TPipe reserves M_MTE1 events 0..2 during construction.
        // Obtain independent fences for QK and PV instead of aliasing them.
        kRead = static_cast<event_t>(pipe.AllocEventID<HardEvent::M_MTE1>());
        vRead = static_cast<event_t>(pipe.AllocEventID<HardEvent::M_MTE1>());
        scoreStored = static_cast<event_t>(pipe.AllocEventID<HardEvent::FIX_M>());
        valueStored = static_cast<event_t>(pipe.AllocEventID<HardEvent::FIX_M>());
        pRead = static_cast<event_t>(pipe.AllocEventID<HardEvent::MTE1_MTE2>());
    }

    __aicore__ inline void finish(TPipe &pipe)
    {
        pipe.ReleaseEventID<HardEvent::M_MTE1>(kRead);
        pipe.ReleaseEventID<HardEvent::M_MTE1>(vRead);
        pipe.ReleaseEventID<HardEvent::FIX_M>(scoreStored);
        pipe.ReleaseEventID<HardEvent::FIX_M>(valueStored);
        pipe.ReleaseEventID<HardEvent::MTE1_MTE2>(pRead);
    }

    __aicore__ inline void run(GM_ADDR work, const Layout &w, int job, int core, int n)
    {
        auto q = l1.Get<int8_t>();
        auto p = q[M * Dim];
        auto kv = p[M * Tile];
        auto meta = work + w.meta + job / Heads * Shape::stride(w);
        auto banks = work + Shape::banks(w) + core * Stages * Bank;
        int tiles = (n + PerTile - 1) / PerTile;
        if (!tiles) return;
        if constexpr (Paired) {
            // Interleave two G4 NZ packets along the M axis, keeping head order.
            constexpr int Half = M / 2;
            auto src = global<int8_t>(work + w.query)[(job / Heads * 2 * Heads + job % Heads) * Half * Dim];
            DataCopyParams stripes{Dim / 32, Half, 0, Half};
            DataCopy(q, src, stripes);
            DataCopy(q[Half * 32], src[Heads * Half * Dim], stripes);
        } else {
            DataCopy(q, global<int8_t>(work + w.query)[job * M * Dim], M * Dim);
        }
        // MTE2 can fetch future K/V while QK and PV occupy separate L0 partitions.
        int desc = 0;
        for (int t = 0; t < Ahead - 1 && t < tiles; ++t) {
            loadKV(kv[t * 2 * Tile * Dim], work, meta, job % Heads, t, desc);
        }
        // Issue QK two tiles ahead of PV. The FIX pipe commits the previous
        // PV in a slot before signalling that the next QK in that slot is ready.
        for (int t = 0; t < tiles + Lead; ++t) {
            if (t < tiles) {
                int slot = t % Stages;
                auto k = kv[(t % Ahead) * 2 * Tile * Dim];
                WaitFlag<HardEvent::MTE2_MTE1>(t % Ahead);
                mm<false>(q, k, banks + slot * Bank, t == 0);
                CrossCoreSetFlag<2, PIPE_FIX>(ScoreReady + slot);
            }
            int prev = t - Lead;
            if (prev >= 0) {
                int slot = prev % Stages;
                auto bank = banks + slot * Bank;
                // Refill the free L1 slot while the vector lanes finish P.
                // The current PV still owns prev % Ahead until mm() completes.
                if (prev) WaitFlag<HardEvent::MTE1_MTE2>(pRead);
                int next = prev + Ahead - 1;
                if (next < tiles)
                    loadKV(kv[(next % Ahead) * 2 * Tile * Dim], work, meta, job % Heads, next, desc);
                CrossCoreWaitFlag(ProbReady + slot);
                // Let MTE2 convert the row-major INT8 probabilities to L1
                // stripes. Both vector lanes have already published their rows.
                Nd2NzParams probLayout{};
                probLayout.ndNum = 1;
                probLayout.nValue = M;
                probLayout.dValue = probLayout.srcDValue = Tile;
                probLayout.dstNzC0Stride = M;
                probLayout.dstNzNStride = 1;
                DataCopy(p, global<int8_t>(bank + POffset), probLayout);
                SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID6);
                WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID6);
                mm<true>(p, kv[(2 * (prev % Ahead) + 1) * Tile * Dim], bank + PVOffset, prev == 0);
                // Only the last three PV tiles lack a subsequent score signal.
                if (prev + Stages >= tiles)
                    CrossCoreSetFlag<2, PIPE_FIX>(ValueReady + slot);
            }
        }
        WaitFlag<HardEvent::M_MTE1>(kRead);
        WaitFlag<HardEvent::M_MTE1>(vRead);
        WaitFlag<HardEvent::FIX_M>(scoreStored);
        WaitFlag<HardEvent::FIX_M>(valueStored);
        WaitFlag<HardEvent::MTE1_MTE2>(pRead);
        // The next job can prefetch Q/K and publish scores immediately.
        // PV is overwritten only after the next job's ProbReady, which is
        // sent after both vector lanes have drained this job's delayed PV.
    }
};
} // namespace a3union
