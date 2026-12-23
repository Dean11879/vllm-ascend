// SPDX-License-Identifier: Apache-2.0
#include "kernel_operator.h"
#define QSA_INLINE __aicore__ inline
#include "layout.h"
#include "prepare.h"
#include "cube.h"
#include "vector.h"

using namespace a3union;

template<bool Paired>
__aicore__ inline void runAttention(GM_ADDR work, GM_ADDR vs, GM_ADDR output, int rows, int length)
{
    using Shape = GroupLayout<Paired>;
    AscendC::TPipe pipe;
    a3union::Layout w(rows, length);
    int core = AscendC::GetBlockIdx();
    if ASCEND_IS_AIV {
        core /= 2;
    }
    Cube<Paired> cube;
    Vector<Paired> vec;
    if ASCEND_IS_AIC {
        cube.init(pipe);
    } else {
        vec.init(pipe);
    }
    for (int job = core; job < w.groups / Shape::Packets * Heads; job += Cores) {
        auto metaEnd = work + w.meta + (job / Heads) * Shape::stride(w) + w.groupBytes;
        int blocks = global<int32_t>(metaEnd - 32).GetValue(0);
        if ASCEND_IS_AIC {
            cube.run(work, w, job, core, blocks);
        } else {
            vec.run(work, vs, output, w, job, core, blocks, rows);
        }
    }
    if ASCEND_IS_AIC {
        cube.finish(pipe);
    }
}

extern "C" __global__ __aicore__ void qsa_a3_int8_attention(GM_ADDR work, GM_ADDR vs, GM_ADDR output,
                                                           int rows, int length)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    if (pairGroups(rows, length)) runAttention<true>(work, vs, output, rows, length);
    else runAttention<false>(work, vs, output, rows, length);
}

namespace a3union {
void launchAttention(void *stream, void *work, void *vs, void *out, int rows, int length)
{
    qsa_a3_int8_attention<<<Cores, nullptr, stream>>>((uint8_t *)work, (uint8_t *)vs, (uint8_t *)out, rows, length);
}
} // namespace a3union
