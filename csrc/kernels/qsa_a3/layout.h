// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <stdint.h>

#ifndef QSA_INLINE
#define QSA_INLINE inline
#endif

namespace a3union {
constexpr int Dim = 256, Page = 128, Heads = 2, Ratio = 8, G = 4, M = G * Ratio;
constexpr int Block = 4, Top = 512, Width = Top + 3, Tile = 128, PerTile = Tile / Block;
constexpr int MaxLength = 132096, Words = MaxLength / Block / 32;
constexpr int Tiles = (G * (Top + 1) + PerTile - 1) / PerTile;
constexpr int Capacity = Tiles * PerTile;
static_assert(PerTile == 32 && Page == Tile && G == 4, "One bit per block of one 128-token page");
constexpr int CountsBytes = (Tiles + 31) / 32 * 32;
constexpr int CountsOffset = Capacity * (4 + 2 + Block * Heads * 4);
constexpr int Cores = 24;
constexpr int Slab = 2 * Page * Dim;
constexpr int Stages = 3;
constexpr int Bank = M * Tile * 4 + M * Tile + M * Dim * 4;

// Cache mirror: [logical page, KV head, K/V, 8 channel stripes, 128 tokens, 32 bytes].
// Addressing by logical page is safe only inside one request.
QSA_INLINE int stripe(int token, int head)
{
    return ((token / Page) * Heads + head) * Slab + (token % Page) * 32;
}

struct Layout {
    int padded, groups, groupBytes, packed, scales, query, qscale, meta, banks, bytes;
    QSA_INLINE Layout(int rows, int length)
    {
        padded = (length + Page - 1) / Page * Page;
        groups = (rows + G - 1) / G;
        packed = 0;
        query = padded * Heads * Dim * 2;
        qscale = query + groups * Heads * M * Dim;
        meta = qscale + groups * Heads * M * 4;
        groupBytes = CountsOffset + CountsBytes + 32;
        banks = meta + groups * groupBytes;
        // K scales are consumed by Prepare before the first attention tile.
        // The ring can reuse their storage, including at maximum context.
        static_assert(Cores * Stages * Bank >= MaxLength * Heads * 4);
        scales = banks;
        bytes = banks + Cores * Stages * Bank;
    }
};

// The writer always emits four-row packets. At most 2048 distinct blocks
// exist up to 8K, so two adjacent packets can share one descriptor + K scales.
// The second packet retains its own 16-bit per-block visibility plane.
constexpr int PairMaskBytes = Capacity * sizeof(uint16_t);
constexpr int PairThreshold = 8192;
// A G8 job doubles the GM ring. Reclaim its extra space from the unused
// per-group records, without changing the allocation or the canonical KV cache.
constexpr int PairMinRows = 512;
static_assert(PairThreshold / Block < Capacity, "Leave space for the clamp sink");
static_assert(PairMinRows / (2 * G) * (CountsOffset + CountsBytes + 32 - PairMaskBytes)
              >= Cores * Stages * Bank, "G8 scratch must fit the original allocation");
QSA_INLINE bool pairGroups(int rows, int length)
{
    return rows >= PairMinRows && rows % (2 * G) == 0 && length <= PairThreshold;
}

template<bool Paired>
struct GroupLayout {
    static constexpr int Packets = Paired ? 2 : 1;
    static constexpr int Rows = G * Packets;
    static constexpr int Matrix = Rows * Ratio;
    static constexpr int Slice = (Matrix / 2) * (Tile + Dim);
    static constexpr int Slot = Bank * Packets;

    QSA_INLINE static int stride(const Layout &w) { return w.groupBytes + (Paired ? PairMaskBytes : 0); }
    QSA_INLINE static int banks(const Layout &w) { return w.meta + (w.groups / Packets) * stride(w); }
};

// One packed uint32 per contiguous run. The AIC consumes the stream in
// tile order. Per-tile counts replace the padding between successive tiles.
QSA_INLINE int firstBlock(uint32_t run) { return run & 0xffffU; }
QSA_INLINE int runLength(uint32_t run) { return run >> 16; }

QSA_INLINE uint8_t countRuns(uint32_t starts, int remaining)
{
    if (remaining < PerTile) starts &= (1U << remaining) - 1;
    // Count the set bits in the 32-lane tile, without a branch for each run.
    starts -= (starts >> 1) & 0x55555555U;
    starts = (starts & 0x33333333U) + ((starts >> 2) & 0x33333333U);
    return (((starts + (starts >> 4)) & 0x0f0f0f0fU) * 0x01010101U) >> 24;
}

QSA_INLINE uint16_t clipTail(uint16_t mask, int token, int visible, int live)
{
    for (int q = 0; q < live; ++q) {
        int rem = visible + q - token;
        if (rem > 0 && rem < Block)
            mask &= ~(uint16_t((15U << rem) & 15U) << (q * Block));
    }
    return mask;
}

// Two already range-checked byte offsets per load. Load eight pairs before
// scattering so independent UB reads can be in flight together on AICore 220.
template<class Pairs, class Flags>
QSA_INLINE void markRow(Pairs row, Flags flags, int length, int q)
{
    const uint8_t bit = (q & 1) ? 0x40 : 0x04;
    for (int j = 0; j < Top / 2; j += 8) {
        uint64_t pair[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) pair[k] = row[j + k];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            flags[static_cast<uint32_t>(pair[k])] = bit;
            flags[pair[k] >> 32] = bit;
        }
    }
    // Invalid picks were clamped to this cell. A partial block is visible
    // independently of TopK. Clear the cell for an exact multiple of four.
    flags[2 * (length / Block)] = (length % Block) ? bit : 0;
}
} // namespace a3union
