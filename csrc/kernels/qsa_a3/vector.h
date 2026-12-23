// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace a3union {
using namespace AscendC;

// Each lane owns two (G4) or four (G8) query tokens x eight heads. Alpha must follow
// the delayed PV, not the most recently issued QK.
template<bool Paired>
class Vector {
    using Shape = GroupLayout<Paired>;
    static constexpr int G = Shape::Rows;
    static constexpr int M = Shape::Matrix;
    static constexpr int Bank = Shape::Slot;
    static constexpr int PartElements = Shape::Slice;
    static constexpr int POffset = 2 * PartElements * sizeof(int32_t);
    static constexpr int Queries = G / 2;
    static constexpr int R = M / 2;
    // Keep alpha(t - Stages) until after probabilities(t) writes alpha(t).
    static constexpr int AlphaSlots = Stages + 1;
    static constexpr float Neg = -1.0e30f;
    TBuf<TPosition::VECCALC> buf;
    LocalTensor<float> sum, maxScore, alpha, acc, qs, ks, vs, fp, tmp, reduce, mask, maskScale, masked;
    LocalTensor<int32_t> raw, score, value;
    LocalTensor<int8_t> prob;
    LocalTensor<half> fp16;
    LocalTensor<uint16_t> visible;

    LocalTensor<uint32_t> offsets, selectors;

    // Expand all query rows of one lane in parallel. One 32-bit gather reads the
    // masks for two adjacent 4-token blocks. The high bit is valid as well.
    __aicore__ inline void gatherMask(int t)
    {
        auto bits = tmp.ReinterpretCast<uint16_t>();
        Gather(tmp, visible[t * PerTile].ReinterpretCast<float>(), offsets, 0, Queries * Tile);
        PipeBarrier<PIPE_V>();
        And(bits, bits, selectors.ReinterpretCast<uint16_t>(), 2 * Queries * Tile);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void probabilities(GM_ADDR bank, int part, int t)
    {
        gatherMask(t);
        Cast(mask, tmp.ReinterpretCast<int32_t>(), RoundMode::CAST_NONE, 64, Queries * Tile / 64,
             UnaryRepeatParams{1, 1, 8, 8});
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
        Cast(fp, score, RoundMode::CAST_NONE, 64, R * Tile / 64, UnaryRepeatParams{1, 1, 8, 8});
        // Once PV shares this transfer, accumulate() releases both inputs.
        if (t < Stages) SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
        PipeBarrier<PIPE_V>();
        // An isolated bit is zero or a signed power of two. A visible bit
        // cancels Neg exactly, including bit 31 after the signed cast.
        FusedMulAdd(mask, maskScale, masked, 64, Queries * Tile / 64, BinaryRepeatParams{1, 1, 1, 8, 8, 0});
        BinaryRepeatParams perCol{1, 1, 1, 16, 16, 0};
        BinaryRepeatParams perRow{1, 1, 0, 16, 16, 1};
        for (int i = 0; i < Tile; i += 64)
            Mul(fp[i], fp[i], ks[t * Tile + i], 64, R, perCol);
        PipeBarrier<PIPE_V>();
        // Fuse each row's Q scale and its exact additive visibility mask.
        // qs is broadcast by head, the bias by token within the group.
        BinaryRepeatParams rowBias{1, 0, 1, 16, 1, 0};
        for (int i = 0; i < Tile; i += 64) {
            #pragma unroll
            for (int q = 0; q < Queries; ++q)
                FusedMulAdd(fp[q * Ratio * Tile + i], qs[q * Ratio * 8], mask[q * Tile + i], 64, Ratio, rowBias);
        }
        PipeBarrier<PIPE_V>();
        // Fold each pair of 64-lane vectors before reducing the row.
        auto folded = raw.ReinterpretCast<float>();
        Max(folded, fp, fp[64], 64, R, BinaryRepeatParams{1, 1, 1, 8, 16, 16});
        PipeBarrier<PIPE_V>();
        WholeReduceMax(reduce, folded, 64, R, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
        PipeBarrier<PIPE_V>();
        Max(reduce, reduce, maxScore, R, 1, BinaryRepeatParams{1, 1, 1, 8, 8, 8});
        PipeBarrier<PIPE_V>();
        auto correction = alpha[(t % AlphaSlots) * R];
        Sub(correction, maxScore, reduce, R, 1, BinaryRepeatParams{1, 1, 1, 8, 8, 8});
        Brcb(tmp, reduce, R / 8, BrcbRepeatParams{1, 8});
        PipeBarrier<PIPE_V>();
        // The old maximum is dead after Sub. Swap the two row buffers
        // so the new maximum survives while reduce is reused for the sum.
        auto previous = maxScore;
        maxScore = reduce;
        reduce = previous;
        for (int i = 0; i < Tile; i += 64)
            Sub(fp[i], fp[i], tmp, 64, R, perRow);
        Exp(correction, correction, R, 1, UnaryRepeatParams{1, 1, 8, 8});
        PipeBarrier<PIPE_V>();
        Exp(fp, fp, 64, R * Tile / 64, UnaryRepeatParams{1, 1, 8, 8});
        PipeBarrier<PIPE_V>();
        Mul(sum, sum, correction, R, 1, BinaryRepeatParams{1, 1, 1, 8, 8, 8});
        // The adjacent 64-wide partial sums form one Softmax row.
        WholeReduceSum(tmp, fp, 64, R * 2, 1, 1, 8);
        PipeBarrier<PIPE_V>();
        ReducePairElem<ReduceType::SUM>(reduce, tmp, 2 * R, 1, 1, 1, 8);
        Muls(fp, fp, 127.f, 64, R * Tile / 64, UnaryRepeatParams{1, 1, 8, 8});
        PipeBarrier<PIPE_V>();
        Add(sum, sum, reduce, R, 1, BinaryRepeatParams{1, 1, 1, 8, 8, 8});
        if constexpr (Paired) {
            // The odd half preserves the side of every INT8 midpoint in [0,127].
            Cast(fp16, fp, RoundMode::CAST_ODD, 64, R * Tile / 64, UnaryRepeatParams{1, 1, 4, 8});
        } else {
            Cast(raw, fp, RoundMode::CAST_RINT, 64, R * Tile / 64, UnaryRepeatParams{1, 1, 8, 8});
            PipeBarrier<PIPE_V>();
            Cast(fp16, raw, RoundMode::CAST_NONE, 64, R * Tile / 64, UnaryRepeatParams{1, 1, 4, 8});
        }
        PipeBarrier<PIPE_V>();
        if (t) WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
        Cast(prob, fp16, RoundMode::CAST_RINT, 128, R * Tile / 128, UnaryRepeatParams{1, 1, 4, 8});
        // One contiguous write per sub-core. NZ conversion runs on AIC.
        fence<HardEvent::V_MTE3>();
        DataCopy(global<int8_t>(bank + POffset)[part * R * Tile], prob, R * Tile);
        CrossCoreSetFlag<2, PIPE_MTE3>(ProbReady + (t % Stages));
        SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
    }

    __aicore__ inline void accumulate(int t)
    {
        // The first PV has no history to rescale. Convert directly into
        // the accumulator, even if this tile is completely masked (PV=0).
        if (t == 0) {
            Cast(acc, value, RoundMode::CAST_NONE, 64, R * Dim / 64, UnaryRepeatParams{1, 1, 8, 8});
            SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
            PipeBarrier<PIPE_V>();
            return;
        }
        Cast(fp, value, RoundMode::CAST_NONE, 64, R * Dim / 64, UnaryRepeatParams{1, 1, 8, 8});
        SetFlag<HardEvent::V_MTE2>(EVENT_ID1);
        Brcb(tmp, alpha[(t % AlphaSlots) * R], R / 8, BrcbRepeatParams{1, 8});
        PipeBarrier<PIPE_V>();
        for (int i = 0; i < Dim; i += 64)
            FusedMulAdd(acc[i], tmp, fp[i], 64, R, BinaryRepeatParams{1, 0, 1, 32, 1, 32});
        PipeBarrier<PIPE_V>();
    }

public:
    __aicore__ inline void init(TPipe &pipe)
    {
        // UB lifetimes: raw doubles as the BF16 output, fp as the delayed PV.
        // Offset the paired hot buffers by two 32-byte lines to spread UB bank accesses.
        constexpr int Skew = Paired ? 64 : 0;
        constexpr int Fp = R * Tile * 4 + Skew;
        constexpr int Acc = Fp + R * Dim * 4 + Skew;
        constexpr int Half = Acc + R * Dim * 4;
        constexpr int Prob = Half + R * Tile * 2;
        constexpr int Vs = Prob + R * Tile;
        constexpr int Tmp = Vs + Dim * 4 + Skew;
        constexpr int Reduce = Tmp + Queries * Tile * 4;
        constexpr int Mask = Reduce + R * 4;
        constexpr int Qs = Mask + Queries * Tile * 4;
        constexpr int Sum = Qs + R * 8 * 4;
        constexpr int MaxBuf = Sum + R * 4;
        constexpr int Alpha = MaxBuf + R * 4;
        constexpr int Offsets = Alpha + AlphaSlots * R * 4;
        constexpr int Selectors = Offsets + Queries * Tile * 4;
        constexpr int Visible = Selectors + Queries * Tile * 4;
        constexpr int Ks = Visible + Capacity * 2 + Skew;
        constexpr int StageOffset = Ks + Capacity * Block * 4;
        constexpr int Lut = StageOffset + PartElements * 4;
        constexpr int Bytes = Lut + (Queries * Tile + 64) * 4;
        static_assert(Bytes <= 192 * 1024 && Fp >= R * Dim * sizeof(bfloat16_t));
        pipe.InitBuffer(buf, Bytes);
        SetDeqScale(half(1.f));
        auto base = buf.Get<uint8_t>();
        maskScale = base[Lut].ReinterpretCast<float>();
        masked = base[Lut + Queries * Tile * 4].ReinterpretCast<float>();
        Duplicate(masked, Neg, 64);
        raw = base.ReinterpretCast<int32_t>();
        score = base[StageOffset].ReinterpretCast<int32_t>();
        value = base[StageOffset + R * Tile * 4].ReinterpretCast<int32_t>();
        fp = base[Fp].ReinterpretCast<float>();
        acc = base[Acc].ReinterpretCast<float>();
        fp16 = base[Half].ReinterpretCast<half>();
        prob = base[Prob].ReinterpretCast<int8_t>();
        vs = base[Vs].ReinterpretCast<float>();
        tmp = base[Tmp].ReinterpretCast<float>();
        reduce = base[Reduce].ReinterpretCast<float>();
        mask = base[Mask].ReinterpretCast<float>();
        qs = base[Qs].ReinterpretCast<float>();
        sum = base[Sum].ReinterpretCast<float>();
        maxScore = base[MaxBuf].ReinterpretCast<float>();
        alpha = base[Alpha].ReinterpretCast<float>();
        offsets = base[Offsets].ReinterpretCast<uint32_t>();
        selectors = base[Selectors].ReinterpretCast<uint32_t>();
        visible = base[Visible].ReinterpretCast<uint16_t>();
        ks = base[Ks].ReinterpretCast<float>();
        for (int j = 0; j < Queries * Tile; ++j) {
            offsets.SetValue(j, (j % Tile) / 8 * 4);
            int q = (Paired ? 0 : GetSubBlockIdx() * 2) + j / Tile;
            uint32_t bit = 1U << (q * Block + j % Block + (j / Block % 2) * 16);
            selectors.SetValue(j, bit);
            maskScale.SetValue(j, -Neg / static_cast<float>(static_cast<int32_t>(bit)));
        }
        fence<HardEvent::S_V>();
    }

    __aicore__ inline void run(GM_ADDR work, GM_ADDR vscale, GM_ADDR output, const Layout &w,
                              int job, int core, int n, int rows)
    {
        int part = GetSubBlockIdx();
        int h = job % Heads;
        auto banks = work + Shape::banks(w) + core * Stages * Bank;
        auto meta = work + w.meta + job / Heads * Shape::stride(w);
        // Pairing changes the consumer only. Q scales still use the original packet/head order.
        int scaleRow = Paired ? ((job / Heads * 2 + part) * Heads + h) * R : job * M + part * R;
        DataCopy(reduce, global<float>(work + w.qscale)[scaleRow], R);
        DataCopy(vs, global<float>(vscale)[h * Dim], Dim);
        if (!n) Duplicate(acc, 0.f, R * Dim);
        Duplicate(sum, 0.f, R);
        // A wholly masked tile has zero mass, even before the first visible KV.
        Duplicate(maxScore, -1.e20f, R);
        int tiles = (n + PerTile - 1) / PerTile;
        fence<HardEvent::MTE2_V>();
        Muls(reduce, reduce, 1.f / 16.f, R);
        PipeBarrier<PIPE_V>();
        Brcb(qs, reduce, R / 8, BrcbRepeatParams{1, 8});
        if (tiles) {
            int maskOffset = Paired && part ? w.groupBytes : Capacity * 4;
            DataCopy(visible, global<uint16_t>(meta + maskOffset), tiles * PerTile);
            DataCopy(ks, global<float>(meta + Capacity * 6)[h * Capacity * Block], tiles * Tile);
            fence<HardEvent::MTE2_V>();
        }
        PipeBarrier<PIPE_V>();
        for (int t = 0; t < tiles + Stages; ++t) {
            int delayed = t - Stages;
            int slot = t % Stages;
            auto bank = banks + slot * Bank;
            auto src = global<int32_t>(bank)[part * PartElements];
            if (t < tiles) {
                CrossCoreWaitFlag(ScoreReady + slot);
                if (t) WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
                // Only QK is valid during the first Stages iterations.
                // In steady state, read both halves before publishing P:
                // that publication lets the cube reuse this slot for PV.
                DataCopy(score, src, delayed >= 0 ? PartElements : R * Tile);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
                probabilities(bank, part, t);
            } else if (delayed >= 0) {
                CrossCoreWaitFlag(ValueReady + slot);
                WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
                DataCopy(value, src[R * Tile], R * Dim);
                fence<HardEvent::MTE2_V>();
            }
            if (delayed >= 0) accumulate(delayed);
        }
        if (tiles) {
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID1);
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
        }
        Maxs(sum, sum, 1.e-20f, R);
        Duplicate(reduce, 1.f, R);
        PipeBarrier<PIPE_V>();
        Muls(sum, sum, 127.f, R);
        PipeBarrier<PIPE_V>();
        Div(sum, reduce, sum, R);
        PipeBarrier<PIPE_V>();
        Brcb(tmp, sum, R / 8, BrcbRepeatParams{1, 8});
        PipeBarrier<PIPE_V>();
        for (int i = 0; i < Dim; i += 64)
            Mul(acc[i], acc[i], tmp, 64, R, BinaryRepeatParams{1, 1, 0, 32, 32, 1});
        PipeBarrier<PIPE_V>();
        for (int i = 0; i < Dim; i += 64)
            Mul(acc[i], acc[i], vs[i], 64, R, BinaryRepeatParams{1, 1, 1, 32, 32, 0});
        PipeBarrier<PIPE_V>();
        auto result = raw.ReinterpretCast<bfloat16_t>();
        Cast(result, acc, RoundMode::CAST_RINT, R * Dim);
        fence<HardEvent::V_MTE3>();
        for (int r = 0; r < Queries; ++r) {
            int token = (job / Heads) * G + part * Queries + r;
            if (token < rows)
                DataCopy(global<bfloat16_t>(output)[(token * Heads + h) * Ratio * Dim],
                         result[r * Ratio * Dim], Ratio * Dim);
        }
        // Protect the final UB result against reuse by the next group.
        fence<HardEvent::MTE3_V>();
        fence<HardEvent::MTE3_MTE2>();
    }
};
} // namespace a3union
