// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace a3union {
using namespace AscendC;

template <typename T>
__aicore__ inline GlobalTensor<T> global(GM_ADDR p)
{
    GlobalTensor<T> tensor;
    tensor.SetGlobalBuffer(reinterpret_cast<__gm__ T *>(p));
    return tensor;
}

template <HardEvent E>
__aicore__ inline void fence()
{
    SetFlag<E>(EVENT_ID0);
    WaitFlag<E>(EVENT_ID0);
}

__aicore__ inline void storeScale(GlobalTensor<float> dst, LocalTensor<float> tmp, float scale)
{
    tmp.SetValue(0, scale);
    fence<HardEvent::S_MTE3>();
    DataCopyPad(dst, tmp, DataCopyExtParams{1, 4, 0, 0, 0});
    fence<HardEvent::MTE3_S>();
}

// Round in FP32. Converting to half before nearest-even would shift ties.
__aicore__ inline void encode(LocalTensor<int8_t> out, LocalTensor<float> x, LocalTensor<int32_t> tmp,
                              LocalTensor<half> fp16, int n)
{
    Cast(tmp, x, RoundMode::CAST_RINT, n);
    PipeBarrier<PIPE_V>();
    // All rounded values fit exactly in half. Unit dequantization avoids
    // a redundant INT32 -> FP32 -> FP16 round trip on V220.
    SetDeqScale(half(1.f));
    Cast(fp16, tmp, RoundMode::CAST_NONE, n);
    PipeBarrier<PIPE_V>();
    Cast(out, fp16, RoundMode::CAST_RINT, n);
    PipeBarrier<PIPE_V>();
}

class Writer {
    TBuf<TPosition::VECCALC> buf;

    // Repack complete prefix pages by stripe. One table lookup and one
    // contiguous burst per stripe instead of 128 individual row writes.
    __aicore__ inline void historyPages(GM_ADDR table, GM_ADDR kc, GM_ADDR vc, GM_ADDR ks, GM_ADDR work,
                                        const Layout &w, int pages, int pitch, int scalePitch, int hnd, int full)
    {
        auto nz = buf.Get<int8_t>();
        auto scales = nz[Slab].ReinterpretCast<float>();
        auto denseKV = nz[Slab + Page * sizeof(float)];
        for (int task = GetBlockIdx(); task < full * Heads; task += GetBlockNum()) {
            int page = task / Heads, head = task % Heads;
            int src = global<int32_t>(table).GetValue(page);
            if (src >= 0 && src < pages) {
                int64_t offset = int64_t(src) * pitch + head * (hnd ? Page : 1) * Dim;
                // Read full token vectors from the physical page. Gather the
                // 32-byte stripes locally on the UB -> GM leg, not in HBM.
                DataCopyParams pageRows{Page, Dim / 32,
                                        static_cast<uint16_t>(hnd ? 0 : (Heads - 1) * Dim / 32), 0};
                DataCopy(denseKV, global<int8_t>(kc)[offset], pageRows);
                DataCopy(denseKV[Page * Dim], global<int8_t>(vc)[offset], pageRows);
                DataCopy(scales, global<float>(ks)[int64_t(src) * scalePitch + head * Page], Page);
                fence<HardEvent::MTE2_V>();
                // One repeat consumes all eight channel stripes of a token.
                CopyRepeatParams scatter{Page, 1, 1, Dim / 32};
                Copy(nz.ReinterpretCast<int32_t>(), denseKV.ReinterpretCast<int32_t>(), 64, Page, scatter);
                Copy(nz[Page * Dim].ReinterpretCast<int32_t>(), denseKV[Page * Dim].ReinterpretCast<int32_t>(),
                     64, Page, scatter);
                fence<HardEvent::V_MTE3>();
            } else {
                Duplicate(nz.ReinterpretCast<int16_t>(), int16_t(0), Slab / 2);
                Duplicate(scales, 0.f, Page);
                fence<HardEvent::V_MTE3>();
            }
            DataCopy(global<int8_t>(work)[task * Slab], nz, Slab);
            DataCopy(global<float>(work + w.scales)[head * w.padded + page * Page], scales, Page);
            fence<HardEvent::MTE3_MTE2>();
            fence<HardEvent::MTE3_V>();
        }
    }

    // One 32-row UB tile serves Q, K and V. Offsets are bytes.
    // History staging uses the same space before current tokens are packed.
    static constexpr int Rows = M;
    static constexpr int Elements = Rows * Dim;
    static constexpr int X = Elements * sizeof(bfloat16_t);
    static constexpr int Aux = X + Elements * sizeof(float);
    static constexpr int HalfScratch = Aux + Elements * sizeof(float);
    static constexpr int Codes = HalfScratch + Elements * sizeof(half);
    static constexpr int Maxima = Codes + Elements;
    static constexpr int Factors = Maxima + 4 * Rows * sizeof(float);
    static constexpr int Broadcast = Factors + 4 * Rows * sizeof(float);
    static constexpr int Scales = Broadcast + 4 * Rows * 8 * sizeof(float);
    static constexpr int Product = Scales + Rows * sizeof(float);
    static constexpr int BufferBytes = Product + Elements * sizeof(float);
    static_assert(Rows == 32 && Page % Rows == 0);
    static_assert(BufferBytes >= 2 * Slab + Page * sizeof(float) && BufferBytes <= 192 * 1024);

    // Q and K use the same per-row scale and compensated rounding.
    template <bool Query>
    __aicore__ inline void quantizeRows()
    {
        auto ub = buf.Get<uint8_t>();
        auto src = ub.ReinterpretCast<bfloat16_t>();
        auto x = ub[X].ReinterpretCast<float>();
        auto aux = ub[Aux].ReinterpretCast<float>();
        auto fp16 = ub[HalfScratch].ReinterpretCast<half>();
        auto codes = ub[Codes].ReinterpretCast<int8_t>();
        auto maxima = ub[Maxima].ReinterpretCast<float>();
        auto factors = ub[Factors].ReinterpretCast<float>();
        auto broadcast = ub[Broadcast].ReinterpretCast<float>();
        auto scale = ub[Scales].ReinterpretCast<float>();
        auto product = ub[Product].ReinterpretCast<float>();
        if constexpr (!Query) Cast(x, src, RoundMode::CAST_NONE, Elements);
        PipeBarrier<PIPE_V>();
        Abs(aux, x, Elements);
        PipeBarrier<PIPE_V>();
        for (int j = 0; j < 4; ++j)
            WholeReduceMax(maxima[j * Rows], aux[j * 64], 64, Rows, 1, 1, 32, ReduceOrder::ORDER_ONLY_VALUE);
        PipeBarrier<PIPE_V>();
        Max(maxima, maxima, maxima[2 * Rows], 2 * Rows);
        PipeBarrier<PIPE_V>();
        Max(maxima, maxima, maxima[Rows], Rows);
        PipeBarrier<PIPE_V>();
        // BF16 maxima have eight significant bits. The high product
        // fits FP32 exactly; adding the low product rounds once to x / 127.
        // Multiplying by a single rounded reciprocal can change a cache scale.
        constexpr float InvHi = 0x1.0204p-7f;
        constexpr float InvLo = 0x1.020408p-28f; // round_fp32(1/127 - InvHi)
        auto ones = maxima[Rows];
        auto lo = maxima[2 * Rows];
        auto bits = maxima[3 * Rows].ReinterpretCast<int32_t>();
        // Only the outgoing scales and NZ stripes are still owned by MTE3.
        // A new Q batch can compute its maxima before waiting for either.
        if constexpr (Query) WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
        Muls(scale, maxima, InvHi, Rows);
        Muls(lo, maxima, InvLo, Rows);
        Duplicate(ones, 1.f, Rows);
        Duplicate(bits, int32_t(-256), Rows);
        PipeBarrier<PIPE_V>();
        Add(scale, scale, lo, Rows);
        PipeBarrier<PIPE_V>();
        Maxs(scale, scale, 0x1p-23f, Rows);
        PipeBarrier<PIPE_V>();
        Div(factors[3 * Rows], ones, scale, Rows);
        And(factors[Rows].ReinterpretCast<uint16_t>(), scale.ReinterpretCast<uint16_t>(),
            bits.ReinterpretCast<uint16_t>(), Rows * 2);
        PipeBarrier<PIPE_V>();
        Muls(factors, factors[3 * Rows], 126.75f / 127.f, Rows);
        Sub(factors[2 * Rows], scale, factors[Rows], Rows);
        PipeBarrier<PIPE_V>();
        Brcb(broadcast, factors, Rows * 4 / 8, BrcbRepeatParams{1, 8});
        PipeBarrier<PIPE_V>();
        BinaryRepeatParams mulRow{1, 1, 0, 32, 32, 1};
        for (int j = 0; j < Dim; j += 64)
            Mul(aux[j], x[j], broadcast, 64, Rows, mulRow);
        PipeBarrier<PIPE_V>();
        Cast(product.ReinterpretCast<int32_t>(), aux, RoundMode::CAST_FLOOR, Elements);
        PipeBarrier<PIPE_V>();
        Cast(aux, product.ReinterpretCast<int32_t>(), RoundMode::CAST_NONE, Elements);
        PipeBarrier<PIPE_V>();
        Adds(aux, aux, 0.5f, Elements);
        for (int k = 1; k <= 2; ++k) {
            PipeBarrier<PIPE_V>();
            for (int j = 0; j < Dim; j += 64)
                Mul(product[j], aux[j], broadcast[k * Rows * 8], 64, Rows, mulRow);
            PipeBarrier<PIPE_V>();
            Sub(x, x, product, Elements);
        }
        PipeBarrier<PIPE_V>();
        for (int j = 0; j < Dim; j += 64)
            Mul(x[j], x[j], broadcast[3 * Rows * 8], 64, Rows, mulRow);
        PipeBarrier<PIPE_V>();
        Add(x, x, aux, Elements);
        PipeBarrier<PIPE_V>();
        encode(codes, x, aux.ReinterpretCast<int32_t>(), fp16, Elements);
    }

    // Reuse the dead FP16 rounding scratch to transpose eight channel
    // stripes in UB. Each DMA block now writes Rows contiguous vectors.
    __aicore__ inline void storeStripes(GlobalTensor<int8_t> dst, LocalTensor<int8_t> codes, int pitch)
    {
        auto nz = buf.Get<uint8_t>()[HalfScratch].ReinterpretCast<int8_t>();
        Copy(nz.ReinterpretCast<int32_t>(), codes.ReinterpretCast<int32_t>(), 64, Rows,
             CopyRepeatParams{Rows, 1, 1, Dim / 32});
        fence<HardEvent::V_MTE3>();
        DataCopy(dst, nz, DataCopyParams{Dim / 32, Rows, 0, static_cast<uint16_t>(pitch - Rows)});
    }

    __aicore__ inline void loadQueries(GM_ADDR q, int job, int rows)
    {
        int token = (job / Heads) * G;
        int base = (token * Heads + job % Heads) * Ratio * Dim;
        int valid = rows - token < G ? rows - token : G;
        auto src = buf.Get<bfloat16_t>();
        if (valid < G) {
            Duplicate(src.ReinterpretCast<int16_t>(), int16_t(0), M * Dim);
            fence<HardEvent::V_MTE2>();
        }
        DataCopy(src, global<bfloat16_t>(q)[base], DataCopyParams{static_cast<uint16_t>(valid),
                 Ratio * Dim / 16, (Heads - 1) * Ratio * Dim / 16, 0});
        SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
    }

    // Once the BF16 input has been cast, MTE2 may refill its slot while
    // Vector quantizes the current four tokens. Only the last group can
    // be partial; its invalid rows are explicitly zero-filled.
    __aicore__ inline void queries(GM_ADDR q, GM_ADDR work, const Layout &w, int rows)
    {
        auto ub = buf.Get<uint8_t>();
        auto codes = ub[Codes].ReinterpretCast<int8_t>();
        auto scale = ub[Scales].ReinterpretCast<float>();
        int jobs = w.groups * Heads;
        int first = GetBlockIdx();
        if (first >= jobs) return;
        loadQueries(q, first, rows);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
        for (int job = first; job < jobs; job += GetBlockNum()) {
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
            Cast(ub[X].ReinterpretCast<float>(), ub.ReinterpretCast<bfloat16_t>(), RoundMode::CAST_NONE, Elements);
            int next = job + GetBlockNum();
            if (next < jobs) {
                fence<HardEvent::V_MTE2>();
                loadQueries(q, next, rows);
            }
            quantizeRows<true>();
            storeStripes(global<int8_t>(work + w.query)[job * M * Dim], codes, M);
            DataCopy(global<float>(work + w.qscale)[job * M], scale, M);
            SetFlag<HardEvent::MTE3_V>(EVENT_ID1);
        }
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID1);
        fence<HardEvent::MTE3_MTE2>();
        fence<HardEvent::V_MTE2>();
    }

    // Coalesce writes only when all 32 physical slots are contiguous
    // and the two scale arrays can be written in aligned 32-byte bursts.
    __aicore__ inline bool writeRows(GM_ADDR k, GM_ADDR v, GM_ADDR vs, GM_ADDR slots, GM_ADDR kc,
                                     GM_ADDR vc, GM_ADDR ks, GM_ADDR work, const Layout &w, int token,
                                     int head, int history, int pages, int pitch, int scalePitch, int hnd)
    {
        const int row = token - history;
        auto mapping = global<int64_t>(slots);
        int64_t first = mapping.GetValue(row);
        if (first < 0 || first >= int64_t(pages) * Page || first % Rows != 0) return false;
        for (int i = 1; i < Rows; ++i)
            if (mapping.GetValue(row + i) != first + i) return false;

        int64_t pg = first / Page;
        int pos = first % Page;
        int64_t offset = pg * pitch + (hnd ? head * Page + pos : pos * Heads + head) * Dim;
        int64_t sk = pg * scalePitch + head * Page + pos;
        if (sk % 8 || offset % 32) return false;

        auto ub = buf.Get<uint8_t>();
        auto src = ub.ReinterpretCast<bfloat16_t>();
        auto x = ub[X].ReinterpretCast<float>();
        auto aux = ub[Aux].ReinterpretCast<float>();
        auto fp16 = ub[HalfScratch].ReinterpretCast<half>();
        auto codes = ub[Codes].ReinterpretCast<int8_t>();
        auto scale = ub[Scales].ReinterpretCast<float>();
        auto mirror = global<int8_t>(work)[stripe(token, head)];
        DataCopyParams load{Rows, Dim / 16, (Heads - 1) * Dim / 16, 0};
        DataCopyParams store{Rows, Dim / 32, static_cast<uint16_t>(0),
                             static_cast<uint16_t>(hnd ? 0 : (Heads - 1) * Dim / 32)};
        for (int part = 0; part < 2; ++part) {
            DataCopy(src, global<bfloat16_t>(part ? v : k)[(row * Heads + head) * Dim], load);
            if (part) DataCopy(aux, global<float>(vs)[head * Dim], Dim);
            fence<HardEvent::MTE2_V>();
            if (part == 0) {
                quantizeRows<false>();
            } else {
                Cast(x, src, RoundMode::CAST_NONE, Elements);
                PipeBarrier<PIPE_V>();
                for (int i = 0; i < Dim; i += 64)
                    Div(x[i], x[i], aux[i], 64, Rows, BinaryRepeatParams{1, 1, 1, 32, 32, 0});
                PipeBarrier<PIPE_V>();
                Maxs(x, x, -128.f, Elements);
                PipeBarrier<PIPE_V>();
                Mins(x, x, 127.f, Elements);
                PipeBarrier<PIPE_V>();
                encode(codes, x, aux.ReinterpretCast<int32_t>(), fp16, Elements);
            }
            storeStripes(mirror[part * Page * Dim], codes, Page);
            DataCopy(global<int8_t>(part ? vc : kc)[offset], codes, store);
            if (!part) {
                DataCopy(global<float>(work + w.scales)[head * w.padded + token], scale, Rows);
                DataCopy(global<float>(ks)[sk], scale, Rows);
            }
            fence<HardEvent::V_MTE2>();
            fence<HardEvent::MTE3_V>();
            fence<HardEvent::MTE3_MTE2>();
        }
        return true;
    }

public:
    __aicore__ inline void run(TPipe &pipe, GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR vs, GM_ADDR table,
                              GM_ADDR slots, GM_ADDR kc, GM_ADDR vc, GM_ADDR ks, GM_ADDR work,
                              int rows, int length, int pages, int pitch, int scalePitch, int hnd)
    {
        Layout w(rows, length);
        pipe.InitBuffer(buf, BufferBytes);
        int history = length - rows;
        historyPages(table, kc, vc, ks, work, w, pages, pitch, scalePitch, hnd, history / Page);
        queries(q, work, w, rows);
        auto data = buf.Get<uint8_t>();
        auto src = data.ReinterpretCast<bfloat16_t>();
        auto x = data[512].ReinterpretCast<float>();
        auto aux = data[1536].ReinterpretCast<float>();
        auto scratch = data[2560].ReinterpretCast<float>();
        auto tmp = data[3584].ReinterpretCast<int32_t>();
        auto fp16 = data[4608].ReinterpretCast<half>();
        auto codes = data[5120].ReinterpretCast<int8_t>();
        auto scaleBuf = data[5632].ReinterpretCast<float>();
        auto mirror = global<int8_t>(work);
        auto keyScales = global<float>(work + w.scales);
        // Full tiles write the native cache and the attention stripes from
        // one quantization. Keep the generic path for mixed or scattered tiles.
        for (int job = (history / Page) * (Page / Rows) * Heads + GetBlockIdx();
             job < (w.padded / Rows) * Heads; job += GetBlockNum()) {
            int start = (job / Heads) * Rows;
            int head = job % Heads;
            if (start >= history && start + Rows <= length &&
                writeRows(k, v, vs, slots, kc, vc, ks, work, w, start, head, history, pages, pitch, scalePitch, hnd))
                continue;
            for (int token = start; token < start + Rows; ++token) {
                int base = stripe(token, head);
                DataCopyParams nz{Dim / 32, 1, 0, Page - 1};
                bool pad = token >= length;
                bool old = token < history;
                int row = token - history;
                int64_t slot = -1;
                if (!pad) {
                    if (old) {
                        int physical = global<int32_t>(table).GetValue(token / Page);
                        slot = int64_t(physical) * Page + token % Page;
                    } else {
                        slot = global<int64_t>(slots).GetValue(row);
                    }
                    pad = slot < 0 || slot >= int64_t(pages) * Page;
                }
                int64_t pg = pad ? 0 : slot / Page;
                int pos = pad ? 0 : slot % Page;
                int64_t offset = pg * pitch + (hnd ? head * Page + pos : pos * Heads + head) * Dim;
                int64_t sk = pg * scalePitch + head * Page + pos;
                for (int part = 0; part < 2; ++part) {
                    float scale = 0;
                    if (pad) {
                        Duplicate(codes.ReinterpretCast<int16_t>(), int16_t(0), Dim / 2);
                        fence<HardEvent::V_MTE3>();
                    } else if (old) {
                        DataCopy(codes, global<int8_t>(part ? vc : kc)[offset], Dim);
                        if (!part) scale = global<float>(ks).GetValue(sk);
                        fence<HardEvent::MTE2_MTE3>();
                    } else {
                        int source = row * Heads + head;
                        DataCopy(src, global<bfloat16_t>(part ? v : k)[source * Dim], Dim);
                        if (part) DataCopy(aux, global<float>(vs)[head * Dim], Dim);
                        fence<HardEvent::MTE2_V>();
                        Cast(x, src, RoundMode::CAST_NONE, Dim);
                        PipeBarrier<PIPE_V>();
                        if (!part) {
                            Abs(aux, x, Dim);
                            PipeBarrier<PIPE_V>();
                            ReduceMax(scaleBuf, aux, scratch, Dim, false);
                            fence<HardEvent::V_S>();
                            scale = scaleBuf.GetValue(0) / 127.0f;
                            if (scale < 0x1p-23f) scale = 0x1p-23f;
                            // Match round_c8_symmetric in c8_utils.py. A direct vector
                            // division can round values on opposite sides of a half step.
                            const float inv = 1.f / scale;
                            union ScaleBits { float value; uint32_t bits; };
                            ScaleBits hi{scale};
                            hi.bits &= 0xffffff00U;
                            Muls(aux, x, inv * (126.75f / 127.f), Dim);
                            PipeBarrier<PIPE_V>();
                            Cast(tmp, aux, RoundMode::CAST_FLOOR, Dim);
                            PipeBarrier<PIPE_V>();
                            Cast(aux, tmp, RoundMode::CAST_NONE, Dim);
                            PipeBarrier<PIPE_V>();
                            Adds(aux, aux, 0.5f, Dim);
                            PipeBarrier<PIPE_V>();
                            Muls(scratch, aux, hi.value, Dim);
                            PipeBarrier<PIPE_V>();
                            Sub(x, x, scratch, Dim);
                            PipeBarrier<PIPE_V>();
                            Muls(scratch, aux, scale - hi.value, Dim);
                            PipeBarrier<PIPE_V>();
                            Sub(x, x, scratch, Dim);
                            PipeBarrier<PIPE_V>();
                            Muls(x, x, inv, Dim);
                            PipeBarrier<PIPE_V>();
                            Add(x, x, aux, Dim);
                        } else {
                            Div(x, x, aux, Dim);
                        }
                        PipeBarrier<PIPE_V>();
                        Maxs(x, x, part ? -128.0f : -127.0f, Dim);
                        PipeBarrier<PIPE_V>();
                        Mins(x, x, 127.0f, Dim);
                        PipeBarrier<PIPE_V>();
                        encode(codes, x, tmp, fp16, Dim);
                        fence<HardEvent::V_MTE3>();
                        DataCopy(global<int8_t>(part ? vc : kc)[offset], codes, Dim);
                    }
                    DataCopy(mirror[base + part * Page * Dim], codes, nz);
                    if (!part) {
                        storeScale(keyScales[head * w.padded + token], scaleBuf, scale);
                        if (!pad && !old) storeScale(global<float>(ks)[sk], scaleBuf, scale);
                    }
                    fence<HardEvent::V_MTE2>();
                    fence<HardEvent::MTE3_V>();
                    fence<HardEvent::MTE3_MTE2>();
                }
            }
        }
    }
};

// Per AIV, reuse the same UB for three short-lived stages.
//   1. Row indices and two byte planes of membership marks.
//   2. Sorted IDs, mask nibbles and run boundaries.
//   3. Two 8K windows of FP32 scales, gathered into the output record.
template<bool Paired>
class Prepare {
    using Shape = GroupLayout<Paired>;
    static constexpr int G = Shape::Rows;
    static constexpr int Window = 8192;
    static constexpr int Windows = (MaxLength + Window - 1) / Window;
    static constexpr int InputBytes = G * Top * sizeof(int32_t);
    static constexpr int WindowBytes = Window * sizeof(float);
    static constexpr int IndexBase = WindowBytes + CountsOffset + CountsBytes + 32;
    static constexpr int EndBytes = (Windows + 7) / 8 * 32;
    static constexpr int WindowBase = IndexBase + Capacity * Block * 4 + 32;
    static constexpr int TableBase = WindowBase + WindowBytes;
    static constexpr int Batch = 256;
    static constexpr int LaneCount = 64;
    static constexpr int TableBytes = (Batch * (Block * 2 + 4) + LaneCount) * 4 + (128 + Batch) * 2;
    static constexpr int BufferBytes = TableBase + TableBytes + EndBytes;
    static_assert(BufferBytes + PairMaskBytes <= 192 * 1024 && Heads == 2 && Block == 4 && Top == 512);
    static_assert(InputBytes + Capacity * 2 + Words * 4 <= WindowBytes);
    static_assert(Capacity * Block * Heads * 4 >= (MaxLength / Block + 1) * 2);
    static_assert(TableBase - IndexBase >= (MaxLength / Block + 1) * 2);
    TBuf<TPosition::VECCALC> buf;

public:
    __aicore__ inline void run(TPipe &pipe, GM_ADDR ids, GM_ADDR work, int rows, int length)
    {
        Layout w(rows, length);
        pipe.InitBuffer(buf, BufferBytes + (Paired ? PairMaskBytes : 0));
        auto raw = buf.Get<uint8_t>();
        auto input = raw.ReinterpretCast<int32_t>();
        auto dst = raw[WindowBytes];
        auto pieces = dst.ReinterpretCast<uint32_t>();
        auto masks = dst[Capacity * 4].ReinterpretCast<uint16_t>();
        auto masks2 = raw[Paired ? BufferBytes : 0].ReinterpretCast<uint16_t>();
        auto scales = dst[Capacity * 6].ReinterpretCast<float>();
        auto pieceCounts = dst[CountsOffset];
        auto count = dst[w.groupBytes - 32].ReinterpretCast<int32_t>();
        auto srcScale = global<float>(work + w.scales);
        auto indexes = raw[IndexBase].ReinterpretCast<uint32_t>();
        auto ends = raw[TableBase + TableBytes].ReinterpretCast<int32_t>();
        // Two byte planes per four queries. Rows 0 and 2 set the low and high byte of one
        // halfword, rows 1 and 3 set the corresponding bytes of the other.
        // Repeated picks in a row store the same value, without read-modify-write.
        auto low = scales.ReinterpretCast<uint16_t>();
        auto high = indexes.ReinterpretCast<uint16_t>();
        // At 8K, each half fits in Capacity entries, including the guard cell.
        constexpr int Plane = Paired ? Capacity : 0;
        auto selected = raw[InputBytes].ReinterpretCast<uint16_t>();
        auto presence = raw[InputBytes + Capacity * 2].ReinterpretCast<uint8_t>();
        auto offsets = raw[TableBase].ReinterpretCast<uint32_t>();
        auto lane = offsets[Batch * 8].ReinterpretCast<int32_t>();
        auto previous = offsets[Batch * 8 + LaneCount];
        auto next = previous[Batch];
        auto zip = next[Batch];
        auto seed = zip[2 * Batch].ReinterpretCast<int16_t>();
        for (int i = 0; i < Batch; ++i) previous.SetValue(i, (i % PerTile ? i - 1 : i) * 2);
        for (int i = 0; i < Batch; ++i) {
            next.SetValue(i, (i + 1) * 2);
            zip.SetValue(2 * i, 2 * i);
            zip.SetValue(2 * i + 1, 2 * (i + Capacity));
        }
        for (int i = 0; i < Batch * Block; ++i) {
            offsets.SetValue(i * 2, (i / Block) * 2);
            offsets.SetValue(i * 2 + 1, Capacity * 2);
        }
        for (int i = 0; i < 64; ++i) lane.SetValue(i, (i % Block) * 4);
        for (int j = 0; j < 128; ++j) seed.SetValue(j, j);
        for (int j = 0; j < 256; ++j) seed.SetValue(128 + j, -32768 + j);
        fence<HardEvent::S_V>();
        for (int g = GetBlockIdx(); g < w.groups / Shape::Packets; g += GetBlockNum()) {
            int begin = g * G;
            int live = rows - begin < G ? rows - begin : G;
            DataCopyPad(input, global<int32_t>(ids)[begin * Width],
                        DataCopyExtParams{static_cast<uint16_t>(live), Top * 4, (Width - Top) * 4, 0, 0},
                        DataCopyPadExtParams<int32_t>{false, 0, 0, 0});
            int visible = length - rows + begin + 1;
            int extent = ((visible + live - 1 + 511) / 512) * 128;
            Duplicate(low, uint16_t(0), extent);
            Duplicate(high, uint16_t(0), extent);
            if constexpr (Paired) {
                Duplicate(low[Plane], uint16_t(0), extent);
                Duplicate(high[Plane], uint16_t(0), extent);
            }
            // Signed min after translating the unsigned order. Redirect invalid
            // picks to the tail cell, which is overwritten once per query below.
            fence<HardEvent::MTE2_V>();
            Adds(input, input, int32_t(INT32_MIN), live * Top);
            PipeBarrier<PIPE_V>();
            for (int q = 0; q < live; ++q)
                Mins(input[q * Top], input[q * Top], int32_t(INT32_MIN + (visible + q) / Block), Top);
            PipeBarrier<PIPE_V>();
            auto addrs = input.ReinterpretCast<uint32_t>();
            ShiftLeft(addrs, addrs, uint32_t(1), live * Top);
            fence<HardEvent::V_S>();
            auto top = reinterpret_cast<__ubuf__ volatile uint64_t *>(input.GetPhyAddr());
            for (int q = 0; q < live; ++q) {
                auto flags = reinterpret_cast<__ubuf__ uint8_t *>((q & 1) ? high.GetPhyAddr() : low.GetPhyAddr())
                              + (q / 4) * Plane * 2 + (q % 4) / 2;
                markRow(top + q * (Top / 2), flags, visible + q, q);
            }
            fence<HardEvent::S_V>();
            Or(low, low, high, extent);
            PipeBarrier<PIPE_V>();
            auto sequence = high.ReinterpretCast<int16_t>();
            // Compute one shared predicate, then compact both masks with exactly the same IDs.
            auto members = low[2 * Plane];
            if constexpr (Paired) {
                Or(low[Plane], low[Plane], high[Plane], extent);
                PipeBarrier<PIPE_V>();
                Or(members, low, low[Plane], extent);
                PipeBarrier<PIPE_V>();
            }
            // Membership is 0x0000..0x4444. Interpreted as FP16, any set bit
            // is positive. Compact IDs and memberships with the same predicate.
            CompareScalar(presence, members.ReinterpretCast<half>(), half(0.f), CMPMODE::GT, extent);
            Adds(sequence, seed, int16_t(0), 128);
            for (int j = 128; j < extent && j < 32768; j *= 2) {
                PipeBarrier<PIPE_V>();
                Adds(sequence[j], sequence, static_cast<int16_t>(j), j);
            }
            if (extent > 32768) Adds(sequence[32768], seed[128], int16_t(0), 256);
            PipeBarrier<PIPE_V>();
            uint64_t total = 0;
            GatherMask(selected, high, presence.ReinterpretCast<uint16_t>(),
                       true, extent, GatherMaskParams{1, 1, 8, 1}, total);
            int n = static_cast<int>(total);
            int tiles = (n + PerTile - 1) / PerTile;
            GatherMask(masks, low, presence.ReinterpretCast<uint16_t>(),
                       true, extent, GatherMaskParams{1, 1, 8, 1}, total);
            if constexpr (Paired)
                GatherMask(masks2, low[Plane], presence.ReinterpretCast<uint16_t>(),
                           true, extent, GatherMaskParams{1, 1, 8, 1}, total);
            PipeBarrier<PIPE_V>();
            if (n) {
                ShiftRight(masks, masks, uint16_t(2), n);
                if constexpr (Paired) ShiftRight(masks2, masks2, uint16_t(2), n);
                PipeBarrier<PIPE_V>();
                auto signedMasks = masks.ReinterpretCast<int16_t>();
                Muls(signedMasks, signedMasks, int16_t(15), n);
                if constexpr (Paired)
                    Muls(masks2.ReinterpretCast<int16_t>(), masks2.ReinterpretCast<int16_t>(), int16_t(15), n);
            }
            fence<HardEvent::V_S>();
            // Count one scale window at a time from the membership bitmap.
            // Only the counts survive. The input buffer is free after markRow.
            constexpr int WindowBlocks = Window / Block;
            int boundary = 0;
            for (int j = 0; j < extent; j += WindowBlocks) {
                if (j + WindowBlocks >= extent) {
                    ends.SetValue(j / WindowBlocks, n);
                    break;
                }
                GatherMask(input.ReinterpretCast<uint16_t>(), high[j],
                           presence[j / 8].ReinterpretCast<uint16_t>(), true,
                           WindowBlocks, GatherMaskParams{1, 1, 8, 1}, total);
                boundary += static_cast<int>(total);
                ends.SetValue(j / WindowBlocks, boundary);
            }
            PipeBarrier<PIPE_V>();
            // Gap-encode each page. Adjacent blocks have delta 1 unless they
            // cross a page. At tile starts compare a block to itself (delta 0).
            int padded = tiles * PerTile;
            int runCount = 0;
            if (n) {
                auto key = low;
                auto prev = low[Capacity];
                auto gap = low[2 * Capacity].ReinterpretCast<int16_t>();
                auto ranks = low[3 * Capacity];
                auto starts = low[5 * Capacity];
                auto lens = low[6 * Capacity];
                auto split = presence.ReinterpretCast<uint32_t>();
                int vec = ((n + 127) / 128) * 128;
                ShiftRight(key, selected, uint16_t(5), padded);
                PipeBarrier<PIPE_V>();
                Add(key.ReinterpretCast<int16_t>(), key.ReinterpretCast<int16_t>(),
                    selected.ReinterpretCast<int16_t>(), padded);
                PipeBarrier<PIPE_V>();
                for (int i = 0; i < n; i += Batch)
                    Gather(prev[i], key[i], previous, 0, padded - i < Batch ? padded - i : Batch);
                PipeBarrier<PIPE_V>();
                Sub(gap, key.ReinterpretCast<int16_t>(), prev.ReinterpretCast<int16_t>(), padded);
                PipeBarrier<PIPE_V>();
                // Only gap == 1 maps to the FP16 bit pattern for 1.0 (0x3c00).
                // Hardware compares FP16 lanes. Invert the equality bitmap to
                // mark the first block in each run, including each tile start.
                Adds(gap, gap, int16_t(0x3c00 - 1), padded);
                PipeBarrier<PIPE_V>();
                CompareScalar(presence, gap.ReinterpretCast<half>(), half(1.f), CMPMODE::EQ, vec);
                PipeBarrier<PIPE_V>();
                Not(presence.ReinterpretCast<uint16_t>(), presence.ReinterpretCast<uint16_t>(), (vec + 15) / 16);
                PipeBarrier<PIPE_V>();
                GatherMask(starts, selected, presence.ReinterpretCast<uint16_t>(),
                           true, n, GatherMaskParams{1, 1, 8, 1}, total);
                GatherMask(ranks, high, presence.ReinterpretCast<uint16_t>(),
                           true, n, GatherMaskParams{1, 1, 8, 1}, total);
                runCount = static_cast<int>(total);
                fence<HardEvent::V_S>();
                ranks.SetValue(runCount, n);
                fence<HardEvent::S_V>();
                for (int i = 0; i < runCount; i += Batch) {
                    int cnt = runCount - i < Batch ? runCount - i : Batch;
                    Gather(lens[i], ranks[i], next, 0, cnt);
                }
                PipeBarrier<PIPE_V>();
                Sub(lens.ReinterpretCast<int16_t>(), lens.ReinterpretCast<int16_t>(),
                    ranks.ReinterpretCast<int16_t>(), runCount);
                PipeBarrier<PIPE_V>();
                for (int i = 0; i < runCount; i += Batch) {
                    int cnt = runCount - i < Batch ? runCount - i : Batch;
                    Gather(pieces[i].ReinterpretCast<uint16_t>(), starts[i], zip, 0, 2 * cnt);
                }
                for (int t = 0; t < tiles; ++t) {
                    pieceCounts.SetValue(t, countRuns(split.GetValue(t), n - t * PerTile));
                }
            }
            fence<HardEvent::V_S>();
            for (int i = n - 1; i >= 0; --i) {
                int t = selected.GetValue(i) * Block;
                if (t + Block <= visible) break;
                masks.SetValue(i, clipTail(masks.GetValue(i), t, visible, Paired ? 4 : live));
                if constexpr (Paired) masks2.SetValue(i, clipTail(masks2.GetValue(i), t, visible + 4, 4));
            }
            count.SetValue(0, n);
            for (int i = n; i < tiles * PerTile; ++i) {
                masks.SetValue(i, 0);
                if constexpr (Paired) masks2.SetValue(i, 0);
            }
            // Each block supplies four consecutive FP32 scales. Replicate the
            // local byte offset across four 32-bit lanes, then add 0,4,8,12.
            auto local = low;
            auto off32 = indexes.ReinterpretCast<int32_t>();
            fence<HardEvent::S_V>();
            if (n) {
                Duplicate(low[Capacity], uint16_t(0), Capacity);
                ShiftLeft(local, selected, uint16_t(5), tiles * PerTile);
                PipeBarrier<PIPE_V>();
                ShiftRight(local, local, uint16_t(1), tiles * PerTile);
                PipeBarrier<PIPE_V>();
                for (int i = 0; i < n; i += Batch) {
                    int cnt = n - i < Batch ? n - i : Batch;
                    Gather(indexes[i * Block].ReinterpretCast<uint16_t>(), local[i], offsets, 0, cnt * 8);
                }
                PipeBarrier<PIPE_V>();
                Add(off32, off32, lane, 64, tiles * 2, BinaryRepeatParams{1, 1, 1, 8, 8, 0});
            }
            fence<HardEvent::V_S>();
            int start = 0;
            if (n % PerTile) {
                for (int h = 0; h < Heads; ++h)
                    Duplicate(scales[h * Capacity * Block + (tiles - 1) * Tile], 0.f, Tile);
                PipeBarrier<PIPE_V>();
                fence<HardEvent::V_S>();
            }
            // Input and sorted IDs are dead now. Reuse their UB range for
            // a second scale window and issue both head loads before gathering.
            fence<HardEvent::V_MTE2>();
            bool pending = false;
            for (int page = 0; start < n && page < Windows; ++page) {
                int end = ends.GetValue(page);
                if (end <= start) continue;
                int first = page * Window;
                int size = w.padded - first;
                if (size > Window) size = Window;
                #pragma unroll
                for (int h = 0; h < Heads; ++h) {
                    if (pending) WaitFlag<HardEvent::V_MTE2>(h);
                    auto win = raw[h == 0 ? WindowBase : 0].ReinterpretCast<float>();
                    DataCopy(win, srcScale[h * w.padded + first], size);
                    if (start & 1) SetFlag<HardEvent::MTE2_S>(h);
                    SetFlag<HardEvent::MTE2_V>(h);
                }
                #pragma unroll
                for (int h = 0; h < Heads; ++h) {
                    auto win = raw[h == 0 ? WindowBase : 0].ReinterpretCast<float>();
                    // V220 Gather requires a 32-byte aligned output and offset array.
                    // An odd window boundary leaves one 16-byte block to peel.
                    int aligned = start + (start & 1);
                    if (start & 1) {
                        WaitFlag<HardEvent::MTE2_S>(h);
                        int offset = indexes.GetValue(start * Block) / sizeof(float);
                        for (int i = 0; i < Block; ++i)
                            scales.SetValue((h * Capacity + start) * Block + i, win.GetValue(offset + i));
                        fence<HardEvent::S_MTE2>();
                    }
                    WaitFlag<HardEvent::MTE2_V>(h);
                    if (aligned < end)
                        Gather(scales[(h * Capacity + aligned) * Block], win, indexes[aligned * Block], 0,
                               (end - aligned) * Block);
                    SetFlag<HardEvent::V_MTE2>(h);
                }
                pending = true;
                start = end;
            }
            if (pending) {
                WaitFlag<HardEvent::V_MTE2>(0);
                WaitFlag<HardEvent::V_MTE2>(1);
            }
            fence<HardEvent::V_S>();

            auto meta = global<uint8_t>(work + w.meta + g * Shape::stride(w));
            fence<HardEvent::S_MTE3>();
            if (tiles) {
                DataCopy(meta, dst, ((runCount + 7) / 8) * 32);
                DataCopy(meta[Capacity * 4], dst[Capacity * 4], tiles * PerTile * 2);
                if constexpr (Paired) DataCopy(meta[w.groupBytes], raw[BufferBytes], tiles * PerTile * 2);
                for (int h = 0; h < Heads; ++h) {
                    int off = Capacity * 6 + h * Capacity * Block * 4;
                    DataCopy(meta[off], dst[off], tiles * Tile * 4);
                }
            }
            DataCopy(meta[CountsOffset], dst[CountsOffset], CountsBytes + 32);
            fence<HardEvent::MTE3_S>();
        }
    }
};
} // namespace a3union
