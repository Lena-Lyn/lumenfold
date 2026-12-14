#include "api/ops/gqa_workspace.h"
#include "api/ops/qsa_indexer.h"
#include "core/device.h"
#include "ops/kernel/fwht256.cuh"
#include "ops/kernel/nvfp4_kv.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <random>
#include <set>
#include <vector>

using namespace sinfer;
using namespace sinfer::test;

namespace {
constexpr int kContext = 1048576;
constexpr int kPages = kContext / kPagedKVPageSize;
constexpr int kPhysicalPages = 257;

void copy(const Tensor& tensor, const void* values) {
    CUDA_CHECK(cudaMemcpy(tensor.data, values, tensor.bytes(), cudaMemcpyHostToDevice));
}

int verify(int dim, int heads, int kv_heads, DType dtype, int batch, int width, bool sparse) {
    DeviceArena arena(96U << 20);
    Tensor q = arena.alloc(DType::BF16, {dim, heads, width, batch});
    Tensor positions = arena.alloc(DType::I32, {width, batch});
    Tensor rows = arena.alloc(DType::I32, {batch});
    Tensor out = arena.alloc(DType::BF16, {dim, heads, width, batch});
    CUDA_CHECK(cudaMemset(q.data, 0, q.bytes()));
    PagedKVBatchLayerView cache;
    cache.head_dim = dim;
    cache.num_kv_heads = kv_heads;
    cache.dtype = dtype;
    cache.k_pages = arena.alloc(dtype, {dim, kPagedKVPageSize, kv_heads, kPhysicalPages});
    cache.v_pages = arena.alloc(dtype, {dim, kPagedKVPageSize, kv_heads, kPhysicalPages});
    cache.block_tables = arena.alloc(DType::I32, {kPages, batch});
    CUDA_CHECK(cudaMemset(cache.k_pages.data, 0, cache.k_pages.bytes()));
    if (dtype == DType::I8) {
        cache.quant_group = 64;
        cache.k_scale_pages = arena.alloc(DType::FP16, {dim / 64, kPagedKVPageSize, kv_heads, kPhysicalPages});
        cache.v_scale_pages = arena.alloc(DType::FP16, {dim / 64, kPagedKVPageSize, kv_heads, kPhysicalPages});
        const std::vector<std::uint16_t> scales(cache.k_scale_pages.numel(), 0x3c00);
        copy(cache.k_scale_pages, scales.data());
        copy(cache.v_scale_pages, scales.data());
    }
    const auto value = [](int physical, int head) { return 1 << ((physical + head) % 4); };
    std::vector<std::uint16_t> bf16(cache.v_pages.numel());
    std::vector<std::uint8_t> codes(cache.v_pages.numel());
    for (int page = 0; page < kPhysicalPages; ++page) {
        for (int head = 0; head < kv_heads; ++head) {
            const auto begin = (page * kv_heads + head) * kPagedKVPageSize * dim;
            const int exponent = (page + head) % 4;
            std::fill_n(bf16.begin() + begin, kPagedKVPageSize * dim, f32_to_bf16(value(page, head)));
            std::fill_n(codes.begin() + begin, kPagedKVPageSize * dim,
                        dtype == DType::I8 ? value(page, head) : 0x38 + 8 * exponent);
        }
    }
    copy(cache.v_pages, dtype == DType::BF16 ? static_cast<void*>(bf16.data()) : codes.data());
    // Repeated read-only pages represent a long history without allocating GBs
    // of identical values. Different table rows and fragmented IDs expose address errors.
    std::vector<int> tables(kPages * batch), row_ids(batch);
    for (int row = 0; row < batch; ++row) {
        row_ids[row] = batch - 1 - row;
        for (int page = 0; page < kPages; ++page) {
            tables[row * kPages + page] = (page * 17 + row * 29) % kPhysicalPages;
        }
    }
    copy(cache.block_tables, tables.data());
    copy(rows, row_ids.data());
    constexpr int mask_stride = kContext / 4 / 32;
    Tensor mask = arena.alloc(DType::I32, {mask_stride, width, batch});
    ops::GqaBlockMask selection;
    if (sparse) { selection = {static_cast<std::uint32_t*>(mask.data), mask_stride, 4}; }
    const ops::GqaExecutionEnvelope envelope{1, kContext};
    WorkspaceArena scratch(std::max<std::size_t>(256,
        ops::gqa_attention_history_workspace_capacity_bytes(dim, heads, kv_heads, dtype,
                                                            envelope, batch, width, width)));
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t executable = nullptr;
    const auto run = [&] {
        ops::gqa_attention_cached(q, positions, Tensor{}, rows, 1.0F / std::sqrt(float(dim)),
                                  cache, envelope, scratch, out, stream, selection);
    };
    int failures = 0;
    // The graph is captured at the first history and replayed at the rest, the last a short one.
    for (int context : {262144, 262145, kContext, 300}) {
        std::vector<int> pos(batch * width);
        std::vector<std::uint32_t> bits(mask.numel(), 0);
        std::vector<double> expected(batch * width * kv_heads);
        for (int row = 0; row < batch; ++row) {
            for (int col = 0; col < width; ++col) {
                const int lane = row * width + col;
                const int last = context - width - row * 19 + col;
                pos[lane] = last;
                const std::set<int> selected{1, std::min(65537, last / 4), last / 4};
                for (int block : selected) { bits[lane * mask_stride + block / 32] |= 1U << (block % 32); }
                for (int head = 0; head < kv_heads; ++head) {
                    double sum = 0;
                    int count = 0;
                    if (sparse) {
                        for (int block : selected) {
                            const int n = std::min(4, last + 1 - block * 4);
                            sum += n * value(tables[row_ids[row] * kPages + block * 4 / 64], head);
                            count += n;
                        }
                    } else {
                        for (int page = 0; page <= last / 64; ++page) {
                            const int n = std::min(64, last + 1 - page * 64);
                            sum += n * value(tables[row_ids[row] * kPages + page], head);
                            count += n;
                        }
                    }
                    expected[lane * kv_heads + head] = sum / count;
                }
            }
        }
        copy(positions, pos.data());
        copy(mask, bits.data());
        const auto check = [&] {
            CUDA_CHECK(cudaStreamSynchronize(stream));
            const auto actual = from_device_bf16(out.data, out.numel());
            for (int lane = 0; lane < batch * width; ++lane) {
                for (int head = 0; head < heads; ++head) {
                    const double want = expected[lane * kv_heads + head / (heads / kv_heads)];
                    for (int d = 0; d < dim; ++d) {
                        const auto got = actual[(lane * heads + head) * dim + d];
                        if (!std::isfinite(got) || std::abs(got - want) > 0.02) {
                            std::cerr << "long attention mismatch: context=" << context << " dtype=" << int(dtype)
                                      << " B=" << batch << " W=" << width << " sparse=" << sparse
                                      << " got=" << got << " expected=" << want << '\n';
                            ++failures;
                            return;
                        }
                    }
                }
            }
        };
        run();
        check();
        if (!graph) {
            CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            run();
            CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
            CUDA_CHECK(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0));
        }
        CUDA_CHECK(cudaGraphLaunch(executable, stream));
        check();
    }
    CUDA_CHECK(cudaGraphExecDestroy(executable));
    CUDA_CHECK(cudaGraphDestroy(graph));
    CUDA_CHECK(cudaStreamDestroy(stream));
    return failures;
}

int verify_nvfp4(int dim, int heads, int kv_heads, int batch, int width, bool sparse, bool compact) {
    DeviceArena arena(128U << 20);
    Tensor q             = arena.alloc(DType::BF16, {dim, heads, width, batch});
    Tensor positions     = arena.alloc(DType::I32, {width, batch});
    Tensor valid_columns = arena.alloc(DType::I32, {batch});
    Tensor rows          = arena.alloc(DType::I32, {batch});
    Tensor out           = arena.alloc(DType::BF16, {dim, heads, width, batch});

    PagedKVBatchLayerView cache;
    cache.head_dim      = dim;
    cache.num_kv_heads  = kv_heads;
    cache.dtype         = DType::NVFP4;
    cache.quant_group   = ops::kNvfp4KvGroup;
    cache.k_pages       = arena.alloc(DType::NVFP4, {dim / 2, kPagedKVPageSize, kv_heads, kPhysicalPages});
    cache.v_pages       = arena.alloc(DType::NVFP4, {dim / 2, kPagedKVPageSize, kv_heads, kPhysicalPages});
    cache.k_scale_pages = arena.alloc(DType::FP8_E4M3FN, {dim / 16, kPagedKVPageSize, kv_heads, kPhysicalPages});
    cache.v_scale_pages = arena.alloc(DType::FP8_E4M3FN, {dim / 16, kPagedKVPageSize, kv_heads, kPhysicalPages});
    cache.block_tables  = arena.alloc(DType::I32, {kPages, batch});

    const std::size_t page_cells =
        static_cast<std::size_t>(kPhysicalPages) * kv_heads * kPagedKVPageSize;
    std::vector<std::uint8_t> h_k_codes(page_cells * (dim / 2));
    std::vector<std::uint8_t> h_v_codes(page_cells * (dim / 2));
    std::vector<std::uint8_t> h_k_scales(page_cells * (dim / 16));
    std::vector<std::uint8_t> h_v_scales(page_cells * (dim / 16));
    std::vector<float> h_k_ref(page_cells * dim);
    std::vector<float> h_v_ref(page_cells * dim);

    std::mt19937 rng(4242 + dim * 7 + heads * 13 + width * 3);
    std::uniform_real_distribution<float> kv_dist(-1.2F, 1.2F);
    for (std::size_t c = 0; c < page_cells; ++c) {
        for (int g = 0; g < dim / 16; ++g) {
            float kv16[16], vv16[16];
            for (int i = 0; i < 16; ++i) {
                kv16[i] = kv_dist(rng);
                vv16[i] = kv_dist(rng);
            }
            const auto kq = ops::quantize_nvfp4_kv_group(kv16);
            const auto vq = ops::quantize_nvfp4_kv_group(vv16);
            h_k_scales[c * (dim / 16) + g] = kq.scale;
            h_v_scales[c * (dim / 16) + g] = vq.scale;
            for (int i = 0; i < 8; ++i) {
                h_k_codes[c * (dim / 2) + g * 8 + i] = kq.codes[i];
                h_v_codes[c * (dim / 2) + g * 8 + i] = vq.codes[i];
            }
            for (int i = 0; i < 16; ++i) {
                h_k_ref[c * dim + g * 16 + i] = ops::dequantize_nvfp4_kv(kq.codes[i / 2], i & 1, kq.scale);
                h_v_ref[c * dim + g * 16 + i] = ops::dequantize_nvfp4_kv(vq.codes[i / 2], i & 1, vq.scale);
            }
        }
    }
    copy(cache.k_pages, h_k_codes.data());
    copy(cache.v_pages, h_v_codes.data());
    copy(cache.k_scale_pages, h_k_scales.data());
    copy(cache.v_scale_pages, h_v_scales.data());

    std::vector<int> tables(kPages * batch), row_ids(batch);
    for (int row = 0; row < batch; ++row) {
        row_ids[row] = batch - 1 - row;
        for (int page = 0; page < kPages; ++page) {
            tables[row * kPages + page] = (page * 17 + row * 29) % kPhysicalPages;
        }
    }
    copy(cache.block_tables, tables.data());
    copy(rows, row_ids.data());

    const int q_elems = batch * width * heads * dim;
    std::vector<float> h_q(q_elems);
    std::vector<std::uint16_t> h_q_bf16(q_elems);
    std::uniform_real_distribution<float> q_dist(-1.0F, 1.0F);
    for (int i = 0; i < q_elems; ++i) {
        // Vary magnitudes across heads/rows cleanly to exercise exponent scaling.
        const float boost = ((i / dim) % 3 == 0) ? 12.0F : (((i / dim) % 3 == 1) ? 0.05F : 1.0F);
        const std::uint16_t bits = f32_to_bf16(q_dist(rng) * boost);
        h_q_bf16[i]              = bits;
        h_q[i]                   = bf16_to_f32(bits);
    }
    copy(q, h_q_bf16.data());

    constexpr int kMaskStride    = kContext / 4 / 32;
    constexpr int kCompactStride = 516;
    Tensor mask        = (sparse && !compact) ? arena.alloc(DType::I32, {kMaskStride, width, batch}) : Tensor{};
    Tensor sel_blocks  = (sparse && compact) ? arena.alloc(DType::I32, {kCompactStride, width * batch}) : Tensor{};
    Tensor sel_counts  = (sparse && compact) ? arena.alloc(DType::I32, {width * batch}) : Tensor{};
    ops::GqaBlockMask selection;
    if (sparse && compact) {
        selection.block           = 4;
        selection.selected_blocks = static_cast<const std::int32_t*>(sel_blocks.data);
        selection.selected_counts = static_cast<const std::int32_t*>(sel_counts.data);
        selection.selected_stride = kCompactStride;
    } else if (sparse) {
        selection = {static_cast<std::uint32_t*>(mask.data), kMaskStride, 4};
    }

    const ops::GqaExecutionEnvelope envelope{1, kContext};
    WorkspaceArena scratch(std::max<std::size_t>(
        256, ops::gqa_attention_history_workspace_capacity_bytes(dim, heads, kv_heads, DType::NVFP4,
                                                                 envelope, batch, width, width)));
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));
    cudaGraph_t graph          = nullptr;
    cudaGraphExec_t executable = nullptr;
    int failures               = 0;

    const std::vector<int> contexts =
        sparse ? std::vector<int>{262144, 262145, kContext, 300}
               : std::vector<int>{std::max(width, 9), 64, 300};
    for (int context : contexts) {
        std::vector<int> h_valid(batch, width);
        if (batch > 1 && width > 1) { h_valid[batch - 1] = std::max(1, width - 1); }
        copy(valid_columns, h_valid.data());

        std::vector<int> pos(batch * width);
        std::vector<std::uint32_t> bits(sparse && !compact ? mask.numel() : 0, 0);
        std::vector<std::int32_t> c_blocks(sparse && compact ? sel_blocks.numel() : 0, 0);
        std::vector<std::int32_t> c_counts(sparse && compact ? sel_counts.numel() : 0, 0);
        std::vector<double> expected(static_cast<std::size_t>(batch) * width * heads * dim, 0.0);
        const float attn_scale = 1.0F / std::sqrt(static_cast<float>(dim));
        const int g_group      = heads / kv_heads;

        for (int row = 0; row < batch; ++row) {
            const int vcols = h_valid[row];
            for (int col = 0; col < width; ++col) {
                const int lane = row * width + col;
                const int last = std::max(0, context - width - row * 19 + col);
                pos[lane]      = last;
                if (col >= vcols) { continue; }
                std::vector<int> active_keys;
                if (sparse) {
                    const int last_blk = last / 4;
                    std::set<int> chosen{0, 1, last_blk};
                    const int step = std::max(1, last_blk / 510);
                    for (int blk = 0; blk < last_blk && static_cast<int>(chosen.size()) < 512;
                         blk += step) {
                        chosen.insert(blk);
                    }
                    int idx = 0;
                    for (int blk : chosen) {
                        if (compact) {
                            c_blocks[static_cast<std::size_t>(lane) * kCompactStride + idx++] = blk;
                        } else {
                            bits[static_cast<std::size_t>(lane) * kMaskStride + blk / 32] |=
                                1U << (blk % 32);
                        }
                        for (int k = blk * 4; k < blk * 4 + 4 && k <= last; ++k) {
                            active_keys.push_back(k);
                        }
                    }
                    if (compact) { c_counts[lane] = idx; }
                } else {
                    active_keys.reserve(last + 1);
                    for (int k = 0; k <= last; ++k) { active_keys.push_back(k); }
                }

                for (int h = 0; h < heads; ++h) {
                    const int kvh     = h / g_group;
                    const float* qrow = &h_q[(static_cast<std::size_t>(lane) * heads + h) * dim];
                    std::array<float, 256> q_rot{};
                    if (dim == 256) {
                        sinfer::ops::fwht256_ref(qrow, q_rot.data());
                        qrow = q_rot.data();
                    }
                    double max_s = -1e30;
                    std::vector<double> scores(active_keys.size());
                    for (std::size_t ki = 0; ki < active_keys.size(); ++ki) {
                        const int key    = active_keys[ki];
                        const int phys   = tables[row_ids[row] * kPages + key / kPagedKVPageSize];
                        const std::size_t cell =
                            (static_cast<std::size_t>(phys) * kv_heads + kvh) * kPagedKVPageSize +
                            (key & (kPagedKVPageSize - 1));
                        double dot = 0.0;
                        for (int d = 0; d < dim; ++d) {
                            dot += static_cast<double>(qrow[d]) * h_k_ref[cell * dim + d];
                        }
                        scores[ki] = dot * attn_scale;
                        max_s      = std::max(max_s, scores[ki]);
                    }
                    double sum_w = 0.0;
                    std::vector<double> acc(dim, 0.0);
                    for (std::size_t ki = 0; ki < active_keys.size(); ++ki) {
                        const double w = std::exp(scores[ki] - max_s);
                        sum_w += w;
                        const int key  = active_keys[ki];
                        const int phys = tables[row_ids[row] * kPages + key / kPagedKVPageSize];
                        const std::size_t cell =
                            (static_cast<std::size_t>(phys) * kv_heads + kvh) * kPagedKVPageSize +
                            (key & (kPagedKVPageSize - 1));
                        for (int d = 0; d < dim; ++d) { acc[d] += w * h_v_ref[cell * dim + d]; }
                    }
                    if (dim == 256) {
                        std::array<float, 256> o_in{}, o_rot{};
                        for (int d = 0; d < 256; ++d) {
                            o_in[d] = sum_w > 0.0 ? static_cast<float>(acc[d] / sum_w) : 0.0f;
                        }
                        sinfer::ops::fwht256_ref(o_in.data(), o_rot.data());
                        for (int d = 0; d < 256; ++d) {
                            expected[(static_cast<std::size_t>(lane) * heads + h) * dim + d] =
                                static_cast<double>(o_rot[d]);
                        }
                    } else {
                        for (int d = 0; d < dim; ++d) {
                            expected[(static_cast<std::size_t>(lane) * heads + h) * dim + d] =
                                sum_w > 0.0 ? acc[d] / sum_w : 0.0;
                        }
                    }
                }
            }
        }
        copy(positions, pos.data());
        if (sparse && compact) {
            copy(sel_blocks, c_blocks.data());
            copy(sel_counts, c_counts.data());
        } else if (sparse) {
            copy(mask, bits.data());
        }

        const auto run = [&] {
            ops::gqa_attention_cached(q, positions, valid_columns, rows, attn_scale, cache,
                                      envelope, scratch, out, stream, selection);
        };
        const auto check = [&](const char* phase) {
            CUDA_CHECK(cudaStreamSynchronize(stream));
            const auto actual = from_device_bf16(out.data, out.numel());
            double worst      = 0.0;
            for (int i = 0; i < q_elems; ++i) {
                const float got   = actual[i];
                const double want = expected[i];
                if (!std::isfinite(got)) {
                    std::cerr << "nvfp4 NaN/Inf at " << phase << " ctx=" << context << " B=" << batch
                              << " W=" << width << " compact=" << compact << "\n";
                    ++failures;
                    return;
                }
                const double err = std::abs(static_cast<double>(got) - want);
                worst            = std::max(worst, err);
                const double tol = 0.03 * std::abs(want) + 0.015;
                if (err > tol) {
                    std::cerr << "nvfp4 mismatch phase=" << phase << " ctx=" << context
                              << " dim=" << dim << " G=" << g_group << " B=" << batch
                              << " W=" << width << " sparse=" << sparse << " compact=" << compact
                              << " got=" << got << " want=" << want << " err=" << err << "\n";
                    ++failures;
                    return;
                }
            }
        };

        run();
        check("eager");
        if (!graph) {
            CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            run();
            CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
            CUDA_CHECK(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0));
        }
        CUDA_CHECK(cudaGraphLaunch(executable, stream));
        check("graph");
    }
    CUDA_CHECK(cudaGraphExecDestroy(executable));
    CUDA_CHECK(cudaGraphDestroy(graph));
    CUDA_CHECK(cudaStreamDestroy(stream));
    return failures;
}

// Covers the exact real-model append + attend + decode paths missing from `verify_nvfp4`:
// `ops::gqa_attention` (`nvfp4_kv_append_kernel`), `ops::gqa_attention_packed_prompts`,
// `valid_columns == nullptr`, and the single-seq `PagedKVLayerView` overload, checked tightly
// against CPU FP64 softmax over `quantize_nvfp4_kv_group`.
int verify_nvfp4_append(int dim, int heads, int kv_heads, int width, bool packed) {
    DeviceArena arena(32U << 20);
    const int kAppendPages = 4;
    Tensor q               = arena.alloc(DType::BF16, {dim, heads, width, 1});
    Tensor k               = arena.alloc(DType::BF16, {dim, kv_heads, width, 1});
    Tensor v               = arena.alloc(DType::BF16, {dim, kv_heads, width, 1});
    Tensor positions       = arena.alloc(DType::I32, {width, 1});
    Tensor rows            = arena.alloc(DType::I32, {1});
    Tensor out             = arena.alloc(DType::BF16, {dim, heads, width, 1});

    Tensor q_dec   = arena.alloc(DType::BF16, {dim, heads, 1, 1});
    Tensor k_dec   = arena.alloc(DType::BF16, {dim, kv_heads, 1, 1});
    Tensor v_dec   = arena.alloc(DType::BF16, {dim, kv_heads, 1, 1});
    Tensor pos_dec = arena.alloc(DType::I32, {1, 1});
    Tensor out_dec = arena.alloc(DType::BF16, {dim, heads, 1, 1});

    PagedKVBatchLayerView cache;
    cache.head_dim      = dim;
    cache.num_kv_heads  = kv_heads;
    cache.dtype         = DType::NVFP4;
    cache.quant_group   = ops::kNvfp4KvGroup;
    cache.k_pages       = arena.alloc(DType::NVFP4, {dim / 2, kPagedKVPageSize, kv_heads, kAppendPages});
    cache.v_pages       = arena.alloc(DType::NVFP4, {dim / 2, kPagedKVPageSize, kv_heads, kAppendPages});
    cache.k_scale_pages = arena.alloc(DType::FP8_E4M3FN, {dim / 16, kPagedKVPageSize, kv_heads, kAppendPages});
    cache.v_scale_pages = arena.alloc(DType::FP8_E4M3FN, {dim / 16, kPagedKVPageSize, kv_heads, kAppendPages});
    cache.block_tables  = arena.alloc(DType::I32, {kAppendPages, 2});

    int dev = 0;
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    const bool hw_e2m1_rn = prop.major >= 10;

    std::vector<int> h_tables(static_cast<std::size_t>(kAppendPages) * 2, 0);
    for (int p = 0; p < kAppendPages; ++p) {
        h_tables[p]                = (p + 2) % kAppendPages;
        // Non-contiguous page mapping {1, 0, 3, 2} exposes page-crossing address errors.
        h_tables[kAppendPages + p] = p ^ 1;
    }
    copy(cache.block_tables, h_tables.data());
    const int table_row = 1;
    copy(rows, &table_row);

    const int total_tok = width + 1;
    std::mt19937 rng(9173 + dim * 5 + heads * 11 + width * 17 + (packed ? 1 : 0));
    std::uniform_real_distribution<float> dist(-1.0F, 1.0F);
    auto fill_bf16 = [&](int count, float spread_hi, float spread_lo, std::vector<float>& f_out,
                         std::vector<std::uint16_t>& b_out) {
        f_out.resize(count);
        b_out.resize(count);
        for (int i = 0; i < count; ++i) {
            const float scale = ((i / 16) % 4 == 0) ? spread_hi
                                                    : (((i / 16) % 4 == 1) ? spread_lo : 1.0F);
            const std::uint16_t bits = f32_to_bf16(dist(rng) * scale);
            b_out[i]                 = bits;
            f_out[i]                 = bf16_to_f32(bits);
        }
    };

    std::vector<float> h_q, h_k, h_v, h_q_dec, h_k_dec, h_v_dec;
    std::vector<std::uint16_t> b_q, b_k, b_v, b_q_dec, b_k_dec, b_v_dec;
    fill_bf16(width * heads * dim, 8.0F, 0.08F, h_q, b_q);
    fill_bf16(width * kv_heads * dim, 4.0F, 0.1F, h_k, b_k);
    fill_bf16(width * kv_heads * dim, 3.0F, 0.1F, h_v, b_v);
    fill_bf16(heads * dim, 8.0F, 0.08F, h_q_dec, b_q_dec);
    fill_bf16(kv_heads * dim, 4.0F, 0.1F, h_k_dec, b_k_dec);
    fill_bf16(kv_heads * dim, 3.0F, 0.1F, h_v_dec, b_v_dec);

    copy(q, b_q.data());
    copy(k, b_k.data());
    copy(v, b_v.data());
    copy(q_dec, b_q_dec.data());
    copy(k_dec, b_k_dec.data());
    copy(v_dec, b_v_dec.data());

    std::vector<int> h_pos(width);
    for (int t = 0; t < width; ++t) { h_pos[t] = t; }
    copy(positions, h_pos.data());
    const int dec_pos = width;
    copy(pos_dec, &dec_pos);

    std::vector<float> ref_k(static_cast<std::size_t>(total_tok) * kv_heads * dim);
    std::vector<float> ref_v(static_cast<std::size_t>(total_tok) * kv_heads * dim);
    auto quant_group_hw = [&](const float* vals, float* out_deq) {
        auto g = ops::quantize_nvfp4_kv_group(vals);
        if (g.scale == 0) {
            for (int i = 0; i < 16; ++i) { out_deq[i] = 0.0F; }
            return;
        }
        const float sc = ops::nvfp4_e4m3_to_float(g.scale);
        for (int i = 0; i < 16; ++i) {
            if (hw_e2m1_rn && std::fabs(vals[i] / sc) == 0.25F) {
                out_deq[i] = 0.0F;
            } else {
                out_deq[i] = ops::dequantize_nvfp4_kv(g.codes[i / 2], i & 1, g.scale);
            }
        }
    };
    for (int t = 0; t < total_tok; ++t) {
        for (int kvh = 0; kvh < kv_heads; ++kvh) {
            const float* ks =
                (t < width) ? &h_k[(t * kv_heads + kvh) * dim] : &h_k_dec[kvh * dim];
            const float* vs =
                (t < width) ? &h_v[(t * kv_heads + kvh) * dim] : &h_v_dec[kvh * dim];
            std::array<float, 256> k_rot{}, v_rot{};
            if (dim == 256) {
                sinfer::ops::fwht256_ref(ks, k_rot.data());
                sinfer::ops::fwht256_ref(vs, v_rot.data());
                ks = k_rot.data();
                vs = v_rot.data();
            }
            for (int g = 0; g < dim / 16; ++g) {
                const std::size_t off =
                    (static_cast<std::size_t>(t) * kv_heads + kvh) * dim + g * 16;
                quant_group_hw(ks + g * 16, &ref_k[off]);
                quant_group_hw(vs + g * 16, &ref_v[off]);
            }
        }
    }

    const float attn_scale = 1.0F / std::sqrt(static_cast<float>(dim));
    const int g_group      = heads / kv_heads;
    auto eval_ref          = [&](const std::vector<float>& qv, int q_tok0, int q_n) {
        std::vector<double> expected(static_cast<std::size_t>(q_n) * heads * dim, 0.0);
        for (int lt = 0; lt < q_n; ++lt) {
            const int last = q_tok0 + lt;
            for (int h = 0; h < heads; ++h) {
                const int kvh     = h / g_group;
                const float* qrow = &qv[(lt * heads + h) * dim];
                std::array<float, 256> q_rot{};
                if (dim == 256) {
                    sinfer::ops::fwht256_ref(qrow, q_rot.data());
                    qrow = q_rot.data();
                }
                double max_s = -1e30;
                std::vector<double> scores(last + 1);
                for (int key = 0; key <= last; ++key) {
                    const float* krow = &ref_k[(key * kv_heads + kvh) * dim];
                    double dot        = 0.0;
                    for (int d = 0; d < dim; ++d) { dot += static_cast<double>(qrow[d]) * krow[d]; }
                    scores[key] = dot * attn_scale;
                    max_s       = std::max(max_s, scores[key]);
                }
                double sum_w = 0.0;
                std::vector<double> acc(dim, 0.0);
                for (int key = 0; key <= last; ++key) {
                    const double w    = std::exp(scores[key] - max_s);
                    sum_w += w;
                    const float* vrow = &ref_v[(key * kv_heads + kvh) * dim];
                    for (int d = 0; d < dim; ++d) { acc[d] += w * vrow[d]; }
                }
                if (dim == 256) {
                    std::array<float, 256> o_in{}, o_rot{};
                    for (int d = 0; d < 256; ++d) {
                        o_in[d] = sum_w > 0.0 ? static_cast<float>(acc[d] / sum_w) : 0.0f;
                    }
                    sinfer::ops::fwht256_ref(o_in.data(), o_rot.data());
                    for (int d = 0; d < 256; ++d) {
                        expected[(lt * heads + h) * dim + d] = static_cast<double>(o_rot[d]);
                    }
                } else {
                    for (int d = 0; d < dim; ++d) {
                        expected[(lt * heads + h) * dim + d] = sum_w > 0.0 ? acc[d] / sum_w : 0.0;
                    }
                }
            }
        }
        return expected;
    };

    const auto exp_prefill = eval_ref(h_q, 0, width);
    const auto exp_decode  = eval_ref(h_q_dec, width, 1);

    const ops::GqaExecutionEnvelope env{1, static_cast<std::uint32_t>(total_tok)};
    WorkspaceArena scratch(std::max<std::size_t>(
        256, ops::gqa_attention_workspace_capacity_bytes(dim, heads, kv_heads, DType::NVFP4, env,
                                                         1, 1, width)));
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));

    int failures     = 0;
    auto check_tight = [&](const char* label, const Tensor& got_t, const std::vector<double>& want_v) {
        CUDA_CHECK(cudaStreamSynchronize(stream));
        const auto actual = from_device_bf16(got_t.data, got_t.numel());
        for (std::size_t i = 0; i < want_v.size(); ++i) {
            const float got   = actual[i];
            const double want = want_v[i];
            if (!std::isfinite(got)) {
                std::cerr << "nvfp4 append NaN/Inf at " << label << "\n";
                ++failures;
                return;
            }
            const double err = std::abs(static_cast<double>(got) - want);
            const double tol =
                (dim == 256 ? 0.015 : 0.008) * std::abs(want) + (dim == 256 ? 0.012 : 0.003);
            if (err > tol) {
                std::cerr << "nvfp4 append mismatch at " << label << " dim=" << dim
                          << " G=" << g_group << " W=" << width << " got=" << got
                          << " want=" << want << " err=" << err << "\n";
                ++failures;
                return;
            }
        }
    };

    if (packed) {
        Tensor q3 = q.view({dim, heads, width});
        Tensor k3 = k.view({dim, kv_heads, width});
        Tensor v3 = v.view({dim, kv_heads, width});
        Tensor p1 = positions.view({width});
        Tensor o3 = out.view({dim, heads, width});
        std::vector<ops::GqaPackedSegment> segs{{0, width, table_row, env}};
        ops::gqa_attention_packed_prompts(q3, k3, v3, p1, segs, attn_scale, cache, scratch, o3,
                                          stream);
    } else {
        ops::gqa_attention(q, k, v, positions, Tensor{}, rows, attn_scale, cache, env, scratch, out,
                           stream);
    }
    check_tight(packed ? "packed_prefill" : "gqa_attention_prefill", out, exp_prefill);

    ops::gqa_attention(q_dec, k_dec, v_dec, pos_dec, Tensor{}, rows, attn_scale, cache, env,
                       scratch, out_dec, stream);
    check_tight("append_then_decode_w1", out_dec, exp_decode);

    PagedKVLayerView single_view{
        .k_pages       = cache.k_pages,
        .v_pages       = cache.v_pages,
        .k_scale_pages = cache.k_scale_pages,
        .v_scale_pages = cache.v_scale_pages,
        .indexer_pages = {},
        .indexer_tail  = {},
        .block_table   = cache.block_tables.slice(1, table_row, 1).view({kAppendPages}),
        .head_dim      = dim,
        .num_kv_heads  = kv_heads,
        .dtype         = DType::NVFP4,
        .quant_group   = ops::kNvfp4KvGroup,
    };
    Tensor q3_dec = q_dec.view({dim, heads, 1});
    Tensor p1_dec = pos_dec.view({1});
    Tensor o3_dec = out_dec.view({dim, heads, 1});
    ops::gqa_attention_cached(q3_dec, p1_dec, attn_scale, single_view, env, scratch, o3_dec, stream);
    check_tight("single_layer_view_cached_w1", out_dec, exp_decode);

    CUDA_CHECK(cudaStreamDestroy(stream));
    return failures;
}

// Evaluates FWHT-256 NVFP4 KV accuracy against exact BF16 KV reference on realistic
// outlier-channel + subnormal-magnitude K/V distributions across prefill, decode, and compact QSA.
int verify_nvfp4_fwht256_vs_bf16() {
    DeviceArena arena(32U << 20);
    constexpr int dim      = 256;
    constexpr int heads    = 24;
    constexpr int kv_heads = 2;
    constexpr int pre_w    = 40;
    constexpr int pages    = 2;
    const float attn_scale = 1.0F / std::sqrt(static_cast<float>(dim));

    Tensor q_pre   = arena.alloc(DType::BF16, {dim, heads, pre_w, 1});
    Tensor k_pre   = arena.alloc(DType::BF16, {dim, kv_heads, pre_w, 1});
    Tensor v_pre   = arena.alloc(DType::BF16, {dim, kv_heads, pre_w, 1});
    Tensor pos_pre = arena.alloc(DType::I32, {pre_w, 1});
    Tensor o_nv4   = arena.alloc(DType::BF16, {dim, heads, pre_w, 1});
    Tensor o_bf16  = arena.alloc(DType::BF16, {dim, heads, pre_w, 1});
    Tensor q_dec   = arena.alloc(DType::BF16, {dim, heads, 1, 1});
    Tensor k_dec   = arena.alloc(DType::BF16, {dim, kv_heads, 1, 1});
    Tensor v_dec   = arena.alloc(DType::BF16, {dim, kv_heads, 1, 1});
    Tensor pos_dec = arena.alloc(DType::I32, {1, 1});
    Tensor od_nv4  = arena.alloc(DType::BF16, {dim, heads, 1, 1});
    Tensor od_bf16 = arena.alloc(DType::BF16, {dim, heads, 1, 1});
    Tensor rows    = arena.alloc(DType::I32, {1});

    PagedKVBatchLayerView nv_cache;
    nv_cache.head_dim      = dim;
    nv_cache.num_kv_heads  = kv_heads;
    nv_cache.dtype         = DType::NVFP4;
    nv_cache.quant_group   = ops::kNvfp4KvGroup;
    nv_cache.k_pages       = arena.alloc(DType::NVFP4, {dim / 2, kPagedKVPageSize, kv_heads, pages});
    nv_cache.v_pages       = arena.alloc(DType::NVFP4, {dim / 2, kPagedKVPageSize, kv_heads, pages});
    nv_cache.k_scale_pages = arena.alloc(DType::FP8_E4M3FN, {dim / 16, kPagedKVPageSize, kv_heads, pages});
    nv_cache.v_scale_pages = arena.alloc(DType::FP8_E4M3FN, {dim / 16, kPagedKVPageSize, kv_heads, pages});
    nv_cache.block_tables  = arena.alloc(DType::I32, {pages, 1});

    PagedKVBatchLayerView bf_cache;
    bf_cache.head_dim     = dim;
    bf_cache.num_kv_heads = kv_heads;
    bf_cache.dtype        = DType::BF16;
    bf_cache.k_pages      = arena.alloc(DType::BF16, {dim, kPagedKVPageSize, kv_heads, pages});
    bf_cache.v_pages      = arena.alloc(DType::BF16, {dim, kPagedKVPageSize, kv_heads, pages});
    bf_cache.block_tables = arena.alloc(DType::I32, {pages, 1});

    std::vector<int> tbl{0, 1};
    copy(nv_cache.block_tables, tbl.data());
    copy(bf_cache.block_tables, tbl.data());
    int r0 = 0;
    copy(rows, &r0);

    std::mt19937 rng(20261214);
    std::uniform_real_distribution<float> dist(-1.0F, 1.0F);
    auto gen_kv = [&](int count, bool tiny_token) {
        std::vector<std::uint16_t> out(count);
        for (int i = 0; i < count; ++i) {
            const int d = i % dim;
            float val   = tiny_token ? (dist(rng) * 0.003F) : (dist(rng) * 0.25F);
            // Massive channel-wise outlier spike inside group 0 (protected via FWHT-256).
            if (!tiny_token && (d == 3 || d == 7)) { val = (d == 3 ? 16.0F : -12.0F); }
            out[i] = f32_to_bf16(val);
        }
        return out;
    };
    const auto bk_pre = gen_kv(pre_w * kv_heads * dim, false);
    const auto bv_pre = gen_kv(pre_w * kv_heads * dim, false);
    const auto bk_dec = gen_kv(kv_heads * dim, true);
    const auto bv_dec = gen_kv(kv_heads * dim, true);
    std::vector<std::uint16_t> bq_pre(pre_w * heads * dim), bq_dec(heads * dim);
    for (auto& x : bq_pre) { x = f32_to_bf16(dist(rng) * 0.6F); }
    for (auto& x : bq_dec) { x = f32_to_bf16(dist(rng) * 0.6F); }
    copy(q_pre, bq_pre.data());
    copy(k_pre, bk_pre.data());
    copy(v_pre, bv_pre.data());
    copy(q_dec, bq_dec.data());
    copy(k_dec, bk_dec.data());
    copy(v_dec, bv_dec.data());

    std::vector<int> h_pos(pre_w);
    for (int t = 0; t < pre_w; ++t) { h_pos[t] = t; }
    copy(pos_pre, h_pos.data());
    int d_pos = pre_w;
    copy(pos_dec, &d_pos);

    const ops::GqaExecutionEnvelope env{1, pre_w + 1};
    const std::size_t ws_bytes = std::max(
        ops::gqa_attention_workspace_capacity_bytes(dim, heads, kv_heads, DType::NVFP4, env, 1, 1, pre_w),
        ops::gqa_attention_workspace_capacity_bytes(dim, heads, kv_heads, DType::BF16, env, 1, 1, pre_w));
    WorkspaceArena scratch(std::max<std::size_t>(256, ws_bytes));
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));

    ops::gqa_attention(q_pre, k_pre, v_pre, pos_pre, Tensor{}, rows, attn_scale, nv_cache, env,
                       scratch, o_nv4, stream);
    ops::gqa_attention(q_pre, k_pre, v_pre, pos_pre, Tensor{}, rows, attn_scale, bf_cache, env,
                       scratch, o_bf16, stream);
    ops::gqa_attention(q_dec, k_dec, v_dec, pos_dec, Tensor{}, rows, attn_scale, nv_cache, env,
                       scratch, od_nv4, stream);
    ops::gqa_attention(q_dec, k_dec, v_dec, pos_dec, Tensor{}, rows, attn_scale, bf_cache, env,
                       scratch, od_bf16, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    auto cosine_ok = [&](const char* label, const Tensor& t_nv4, const Tensor& t_bf) -> int {
        const auto v4 = from_device_bf16(t_nv4.data, t_nv4.numel());
        const auto vb = from_device_bf16(t_bf.data, t_bf.numel());
        double dot = 0.0, n4 = 0.0, nb = 0.0, max_err = 0.0;
        for (std::size_t i = 0; i < v4.size(); ++i) {
            if (!std::isfinite(v4[i]) || !std::isfinite(vb[i])) {
                std::cerr << label << ": non-finite value\n";
                return 1;
            }
            const double a = v4[i], b = vb[i];
            dot += a * b;
            n4 += a * a;
            nb += b * b;
            max_err = std::max(max_err, std::abs(a - b));
        }
        const double cos = (n4 > 0.0 && nb > 0.0) ? (dot / (std::sqrt(n4) * std::sqrt(nb))) : 0.0;
        if (cos < 0.995 || max_err > 0.65) {
            std::cerr << label << ": FWHT256 NVFP4 vs BF16 degraded cos=" << cos
                      << " max_err=" << max_err << '\n';
            return 1;
        }
        return 0;
    };

    int failures = 0;
    failures += cosine_ok("fwht256_prefill_vs_bf16", o_nv4, o_bf16);
    failures += cosine_ok("fwht256_decode_vs_bf16", od_nv4, od_bf16);
    CUDA_CHECK(cudaStreamDestroy(stream));
    return failures;
}
}

int main() {
    if (cuda_unavailable()) { return 77; }
    try {
        int failures = 0;
        for (auto dtype : {DType::BF16, DType::FP8_E4M3FN}) {
            failures += verify(512, 64, 1, dtype, 1, 1, false);
            failures += verify(512, 64, 1, dtype, 2, 4, true);
            failures += verify(512, 64, 1, dtype, 1, 17, true);
        }
        failures += verify(256, 24, 4, DType::I8, 1, 1, false);
        failures += verify(256, 24, 4, DType::I8, 2, 6, false);
        // Qwen3-8B's query group (no tuned kernels) and the 35B's. Over BF16 an H100 runs these
        // rows on FlashAttention-3, each history split as its scheduler decides from the lengths
        // a replay reads. Over e4m3 they stay on the split-KV kernels: FA3's FP8 kernel sums P.V
        // on FP8 wgmma, whose accumulator lost a third of this uniform average at 262K keys and
        // five sixths at 1M.
        for (auto dtype : {DType::BF16, DType::FP8_E4M3FN}) {
            failures += verify(128, 32, 8, dtype, 3, 1, false);
            failures += verify(256, 16, 2, dtype, 2, 4, false);
        }
        failures += verify_nvfp4(256, 24, 2, 1, 1, true, true);
        failures += verify_nvfp4(256, 24, 2, 2, 1, true, true);
        failures += verify_nvfp4(256, 24, 2, 1, 8, true, true);
        failures += verify_nvfp4(256, 24, 2, 2, 8, true, true);
        failures += verify_nvfp4(256, 24, 2, 1, 16, true, true);
        failures += verify_nvfp4(256, 24, 2, 1, 32, true, true);
        failures += verify_nvfp4(256, 24, 2, 1, 691, true, true);
        failures += verify_nvfp4(256, 24, 2, 1, 32, false, false);
        failures += verify_nvfp4(256, 24, 2, 1, 38, false, false);
        failures += verify_nvfp4(256, 24, 2, 1, 1, false, false);
        failures += verify_nvfp4(256, 24, 2, 1, 8, false, false);
        failures += verify_nvfp4(256, 24, 2, 2, 8, false, false);
        failures += verify_nvfp4(256, 24, 2, 1, 9, false, false);
        failures += verify_nvfp4(128, 16, 4, 1, 38, false, false);
        failures += verify_nvfp4(128, 8, 8, 2, 15, false, false);
        failures += verify_nvfp4(64, 4, 4, 1, 38, false, false);
        failures += verify_nvfp4(64, 12, 4, 2, 15, false, false);
        failures += verify_nvfp4(256, 16, 2, 1, 8, true, true);
        failures += verify_nvfp4(256, 16, 2, 1, 16, true, true);
        failures += verify_nvfp4(256, 16, 2, 1, 350, true, true);
        failures += verify_nvfp4(256, 16, 2, 2, 16, true, true);
        failures += verify_nvfp4(128, 16, 4, 1, 32, true, true);
        failures += verify_nvfp4(64, 12, 4, 1, 32, true, true);
        failures += verify_nvfp4_append(256, 24, 2, 38, false);
        failures += verify_nvfp4_append(256, 24, 2, 38, true);
        failures += verify_nvfp4_append(256, 16, 2, 38, true);
        failures += verify_nvfp4_append(256, 24, 2, 128, false);
        failures += verify_nvfp4_append(256, 16, 2, 128, false);
        failures += verify_nvfp4_fwht256_vs_bf16();
        std::cout << "long-context attention: " << (failures ? "FAIL" : "PASS") << '\n';
        return failures != 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
