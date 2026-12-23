// SPDX-License-Identifier: Apache-2.0
#include <torch/extension.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>
#include <torch_npu/csrc/framework/OpCommand.h>
#include "layout.h"

namespace a3union {
void launch(void *stream, void *q, void *k, void *v, void *ids, void *table, void *slots, void *vs,
            void *kc, void *vc, void *ks, void *out, void *work, int rows, int length, int pages,
            int pitch, int scalePitch, int hnd);

static int64_t workspaceSize(int64_t rows, int64_t length)
{
    TORCH_CHECK(rows > 0 && rows <= 8192 && rows <= length && length <= MaxLength, "Invalid A3 Union lengths");
    return Layout(rows, length).bytes;
}

static void prefill(const at::Tensor &q, const at::Tensor &k, const at::Tensor &v, const at::Tensor &ids,
                    const at::Tensor &table, const at::Tensor &slots, const at::Tensor &vs,
                    const at::Tensor &kc, const at::Tensor &vc, const at::Tensor &ks,
                    const at::Tensor &out, const at::Tensor &work, int64_t length)
{
    const int64_t rows = q.size(0);
    const int64_t bytes = workspaceSize(rows, length);
    const auto device = q.device();
    TORCH_CHECK(device.type() == c10::DeviceType::PrivateUse1, "A3 Union requires NPU tensors");
    c10_npu::NPUGuard guard(device);
    auto check = [&](const at::Tensor &x, at::ScalarType dtype, at::IntArrayRef shape) {
        TORCH_CHECK(x.device() == device && x.scalar_type() == dtype && x.sizes() == shape && x.is_contiguous(),
                    "Invalid A3 Union tensor: ", x.sizes(), " ", x.scalar_type());
    };
    check(q, at::kBFloat16, {rows, Heads * Ratio, Dim});
    check(k, at::kBFloat16, {rows, Heads, Dim});
    check(v, at::kBFloat16, k.sizes());
    check(out, at::kBFloat16, q.sizes());
    check(ids, at::kInt, {rows, Width});
    check(slots, at::kLong, {rows});
    check(vs, at::kFloat, {Heads, Dim});
    check(table, at::kInt, {table.numel()});
    check(work, at::kByte, {work.numel()});
    TORCH_CHECK(work.numel() >= bytes && table.numel() * Page >= length, "A3 Union scratch or table too small");
    const auto pages = kc.size(0);
    const bool hnd = kc.size(1) == Heads;
    TORCH_CHECK(pages > 0 && pages <= INT32_MAX / Page && kc.dim() == 4 &&
                kc.size(1) == (hnd ? Heads : Page) && kc.size(2) == (hnd ? Page : Heads) &&
                kc.size(3) == Dim && vc.sizes() == kc.sizes() && vc.strides() == kc.strides() &&
                ks.sizes() == at::IntArrayRef({pages, Heads, Page, 1}), "Bad A3 cache shape");
    for (auto x : {kc, vc, ks}) {
        TORCH_CHECK(x.device() == device && x.select(0, 0).is_contiguous() &&
                    x.stride(0) >= x.numel() / pages && x.stride(0) <= INT32_MAX, "Bad A3 cache strides");
    }
    TORCH_CHECK(kc.scalar_type() == at::kChar && vc.scalar_type() == at::kChar && ks.scalar_type() == at::kFloat,
                "Expected INT8 KV and FP32 key scales");
    auto stream = c10_npu::getCurrentNPUStream().stream();
    at_npu::native::OpCommand cmd;
    cmd.Name("QsaA3Int8UnionPrefill");
    cmd.SetCustomHandler([=]() -> int {
        launch(stream, q.data_ptr(), k.data_ptr(), v.data_ptr(), ids.data_ptr(), table.data_ptr(),
               slots.data_ptr(), vs.data_ptr(), kc.data_ptr(), vc.data_ptr(), ks.data_ptr(),
               out.data_ptr(), work.data_ptr(), rows, length, pages, kc.stride(0), ks.stride(0), hnd);
        return 0;
    });
    cmd.Run();
}
} // namespace a3union

TORCH_LIBRARY_FRAGMENT(_C_ascend, m)
{
    m.def("a3_union_workspace_size(int rows, int length) -> int", &a3union::workspaceSize);
    m.def("a3_union_prefill(Tensor q, Tensor k, Tensor v, Tensor indices, Tensor table, Tensor slots, Tensor v_scale, "
          "Tensor(a!) kc, Tensor(b!) vc, Tensor(c!) ks, Tensor(d!) out, Tensor(e!) work, int length) -> ()");
    m.impl("a3_union_prefill", torch::kPrivateUse1, &a3union::prefill);
}
