// SPDX-License-Identifier: Apache-2.0
#include "kernel_operator.h"
#define QSA_INLINE __aicore__ inline
#include "layout.h"
#include "prepare.h"

using namespace a3union;

extern "C" __global__ __aicore__ void qsa_a3_union_meta(GM_ADDR ids, GM_ADDR work, int rows, int length)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    AscendC::TPipe pipe;
    if (pairGroups(rows, length)) Prepare<true>().run(pipe, ids, work, rows, length);
    else Prepare<false>().run(pipe, ids, work, rows, length);
}

namespace a3union {
void launchMeta(void *stream, void *ids, void *work, int rows, int length)
{
    qsa_a3_union_meta<<<Cores * 2, nullptr, stream>>>((uint8_t *)ids, (uint8_t *)work, rows, length);
}
} // namespace a3union
