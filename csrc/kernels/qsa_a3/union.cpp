// SPDX-License-Identifier: Apache-2.0
#include "kernel_operator.h"
#define QSA_INLINE __aicore__ inline
#include "layout.h"
#include "prepare.h"

using namespace a3union;

extern "C" __global__ __aicore__ void qsa_a3_pack(GM_ADDR q, GM_ADDR k, GM_ADDR v, GM_ADDR vs,
    GM_ADDR table, GM_ADDR slots, GM_ADDR kc, GM_ADDR vc, GM_ADDR ks, GM_ADDR work,
    int rows, int length, int pages, int pitch, int scalePitch, int hnd)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    AscendC::TPipe pipe;
    Writer writer;
    writer.run(pipe, q, k, v, vs, table, slots, kc, vc, ks, work, rows, length, pages, pitch, scalePitch, hnd);
}

namespace a3union {
void launchMeta(void *stream, void *ids, void *work, int rows, int length);
void launchAttention(void *stream, void *work, void *vs, void *out, int rows, int length);

void launch(void *stream, void *q, void *k, void *v, void *ids, void *table, void *slots, void *vs,
            void *kc, void *vc, void *ks, void *out, void *work, int rows, int length, int pages,
            int pitch, int scalePitch, int hnd)
{
    qsa_a3_pack<<<Cores * 2, nullptr, stream>>>((uint8_t *)q, (uint8_t *)k, (uint8_t *)v, (uint8_t *)vs,
        (uint8_t *)table, (uint8_t *)slots, (uint8_t *)kc, (uint8_t *)vc, (uint8_t *)ks, (uint8_t *)work,
        rows, length, pages, pitch, scalePitch, hnd);
    launchMeta(stream, ids, work, rows, length);
    launchAttention(stream, work, vs, out, rows, length);
}
} // namespace a3union
