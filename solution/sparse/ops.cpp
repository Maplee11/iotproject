// S01–S05 自检。用固定张量走课程版 ggml 的 CPU 算子，无需模型权重。
#include "ggml.h"
#include "ggml-cpu.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <string>

static void test(int threads, int group, int pools, int live, bool ties, const std::string & dir) {
    auto * ctx = ggml_init({32u << 20, nullptr, false});
    const int take = std::min(pools, 512), cells = pools*4 + 3;
    const int cols = std::min(pools, group*take)*4 + group*3;
    auto * scores = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, pools, group);
    auto * blocks = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 4, pools);
    auto * tail = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 3, group);
    // 非连续的物理行号。相邻查询只共享一部分可见位置，尾部有填充。
    for (int i = 0; i < pools*4; ++i)
        ((int32_t *)blocks->data)[i] = (i*17) % (pools*4);
    for (int j = 0; j < group; ++j) {
        for (int i = 0; i < pools; ++i) {
            float score = ties ? i%5 : (i*37 + j*23) % pools;
            ((float *)scores->data)[j*pools+i] = i < live ? score : -INFINITY;
        }
        for (int i = 0; i < 3; ++i)
            ((int32_t *)tail->data)[j*3+i] = i < j%4 ? pools*4+i : -1;
    }

    auto * top = ggml_top_k(ctx, scores, take);
    // 与 qwen4exp.cpp 的 qsa_top_k_rows 使用同一内部算子，单独检查行号和掩码。
    auto select = [&](ggml_type type) {
        ggml_tensor * args[] = {top, scores, blocks, tail};
        auto * t = ggml_custom_4d(ctx, type, cols, type == GGML_TYPE_I32 ? 1 : group, 1, 1,
                args, 4, nullptr, GGML_N_TASKS_MAX, const_cast<char *>("ggml_internal_top_k_rows"));
        t->op_params[GGML_INTERNAL_OP_PARAMS] = cells;
        t->op_params[GGML_INTERNAL_OP_PARAMS+1] = group;
        return t;
    };
    auto * rows = select(GGML_TYPE_I32);
    auto * mask = select(GGML_TYPE_F16);
    constexpr int dim = 64;
    auto * q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, dim, group, 16);
    auto * k = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, dim, cells, 2);
    auto * v = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, dim, cells, 2);
    for (int i = 0; i < ggml_nelements(q); ++i)
        ((float *)q->data)[i] = (i%113-56)/64.f;
    for (int i = 0; i < ggml_nelements(k); ++i) {
        ((ggml_fp16_t *)k->data)[i] = ggml_fp32_to_fp16((i%127-63)/64.f);
        ((ggml_fp16_t *)v->data)[i] = ggml_fp32_to_fp16((i%101-50)/64.f);
    }
    auto * out = ggml_flash_attn_ext_rows(ctx, q, k, v, mask, rows, 1.f/8, 0, 0);
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    GGML_ASSERT(ggml_graph_compute_with_ctx(ctx, graph, threads) == GGML_STATUS_SUCCESS);
    for (int i = 0; i < ggml_nelements(out); ++i)
        GGML_ASSERT(std::isfinite(((float *)out->data)[i]));

    // Top-k 本身无序。其余结果按原程序的写出顺序逐字节比较。
    for (int j = 0; j < group; ++j) {
        auto * first = (int32_t *)top->data + j*take;
        std::sort(first, first+take);
    }
    auto save = [&](const char * name, ggml_tensor * t) {
        std::ofstream f(dir + "/" + std::to_string(live) + "-" + name, std::ios::binary);
        f.write((const char *)t->data, ggml_nbytes(t));
        f.close();
        GGML_ASSERT(f.good());
    };
    save("top", top);
    save("rows", rows);
    save("mask", mask);
    save("attention", out);
    ggml_free(ctx);
}

int main(int argc, char ** argv) {
    if (argc != 3) return 2;
    ggml_cpu_init();
    const int threads = std::atoi(argv[1]);
    test(threads, 1, 256, 253, false, argv[2]); // 预算以内，有填充
    test(threads, 1, 768, 745, false, argv[2]); // 单 token 解码
    test(threads, 8, 768, 768, false, argv[2]); // 分组预填充
    test(threads, 8, 768, 733, true, argv[2]);  // 并列分数和屏蔽项
}
