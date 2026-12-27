#include "family/vision_fp8.h"
#include "family/muse_vision_fp8.h"

#include "core/device.h"

#include <cstdio>
#include <map>
#include <mutex>
#include <string>

namespace sinfer::family {
namespace {

std::mutex& registry_mutex() {
    static std::mutex mutex;
    return mutex;
}

std::map<const VisionWeights*, std::weak_ptr<const VisionFp8Weights>>& registry() {
    static std::map<const VisionWeights*, std::weak_ptr<const VisionFp8Weights>> entries;
    return entries;
}

std::map<const VisionWeights*, std::weak_ptr<const MuseVisionFp8Weights>>& muse_registry() {
    static std::map<const VisionWeights*, std::weak_ptr<const MuseVisionFp8Weights>> entries;
    return entries;
}

constexpr std::size_t kAlignment = 256;

std::size_t aligned(std::size_t bytes) { return (bytes + kAlignment - 1) / kAlignment * kAlignment; }

bool device_bf16(const Weight& weight) {
    if (weight.qtype != QType::BF16_CTRL || weight.layout != QuantLayout::Contiguous ||
        weight.qdata == nullptr || weight.n <= 0 || weight.k <= 0 || (weight.k % 8) != 0) {
        return false;
    }
    cudaPointerAttributes attributes{};
    if (cudaPointerGetAttributes(&attributes, weight.qdata) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    return attributes.type == cudaMemoryTypeDevice || attributes.type == cudaMemoryTypeManaged;
}

void skip(const char* why) {
    std::fprintf(stderr, "engine: --vision-fp8 has no effect: %s; the vision tower stays BF16\n", why);
}

std::shared_ptr<const VisionFp8Weights>
prepare_muse_vision_fp8(const VisionWeights& vision, const VisionGeometry& geometry,
                        cudaStream_t stream) {
    using ops::detail::Mxfp8Matrix;
    if (vision.extra_linears.empty() || geometry.layers <= 0) {
        skip("Muse-Glimmer vision tower has no extra_linears");
        return nullptr;
    }
    if (!ops::detail::mxfp8_device_supported()) {
        skip("MXFP8 needs compute capability 10.0 or newer (Blackwell)");
        return nullptr;
    }
    ops::detail::mxfp8_cublaslt_prewarm();

    const auto find_w = [&](const std::string& name) -> const Weight* {
        const auto it = vision.extra_linears.find(name);
        if (it == vision.extra_linears.end() || !device_bf16(it->second)) { return nullptr; }
        return &it->second;
    };

    struct BlockSrc {
        const Weight *query, *key, *value, *output, *fc1, *fc2;
    };
    std::vector<BlockSrc> sources;
    sources.reserve(static_cast<std::size_t>(geometry.layers));
    for (int i = 0; i < geometry.layers; ++i) {
        const std::string p = "layers/" + std::to_string(i) + "/";
        BlockSrc src{find_w(p + "attention/query"),  find_w(p + "attention/key"),
                     find_w(p + "attention/value"),  find_w(p + "attention/output"),
                     find_w(p + "mlp/fc1"),          find_w(p + "mlp/fc2")};
        if (!src.query || !src.key || !src.value || !src.output || !src.fc2) {
            skip("Muse-Glimmer block projections are not device-resident BF16 (--offload-vision?)");
            return nullptr;
        }
        sources.push_back(src);
    }

    const BlockSrc& first = sources.front();
    if (!ops::detail::mxfp8_gemm_available(first.query->n, first.query->k, 1024, true, false) ||
        !ops::detail::mxfp8_gemm_available(first.key->n, first.key->k, 1024, true, false) ||
        !ops::detail::mxfp8_gemm_available(first.value->n, first.value->k, 1024, true, false) ||
        !ops::detail::mxfp8_gemm_available(first.output->n, first.output->k, 1024, true, true) ||
        (first.fc1 && !ops::detail::mxfp8_gemm_available(first.fc1->n, first.fc1->k, 1024, true, false)) ||
        !ops::detail::mxfp8_gemm_available(first.fc2->n, first.fc2->k, 1024, true, true)) {
        skip("cuBLASLt offers no MXFP8 algorithm for Muse-Glimmer vision block projections");
        return nullptr;
    }

    const Weight* proj_src[3] = {find_w("projector/0"), find_w("projector/1"), find_w("projector/2")};
    bool has_proj = proj_src[0] && proj_src[1] && proj_src[2];
    if (has_proj) {
        has_proj =
            ops::detail::mxfp8_gemm_available(proj_src[0]->n, proj_src[0]->k, 256, false, false) &&
            ops::detail::mxfp8_gemm_available(proj_src[1]->n, proj_src[1]->k, 256, false, false) &&
            ops::detail::mxfp8_gemm_available(proj_src[2]->n, proj_src[2]->k, 256, false, false);
    }

    const auto size_of = [](const Weight& w) {
        return aligned(ops::detail::mxfp8_codes_bytes(w.n, w.k)) +
               aligned(ops::detail::mxfp8_scales_bytes(w.n, w.k));
    };
    std::size_t total_bytes = 0;
    for (const auto& s : sources) {
        total_bytes += size_of(*s.query) + size_of(*s.key) + size_of(*s.value) +
                       size_of(*s.output) + (s.fc1 ? size_of(*s.fc1) : 0) + size_of(*s.fc2);
    }
    if (has_proj) {
        total_bytes += size_of(*proj_src[0]) + size_of(*proj_src[1]) + size_of(*proj_src[2]);
    }

    auto* raw = new VisionFp8Weights();
    raw->bytes = total_bytes;
    CUDA_CHECK(cudaGetDevice(&raw->device));
    if (const cudaError_t status = cudaMalloc(&raw->storage, total_bytes); status != cudaSuccess) {
        (void)cudaGetLastError();
        raw->storage = nullptr;
        delete raw;
        skip("the Muse-Glimmer MXFP8 vision copies do not fit in device memory");
        return nullptr;
    }

    CUDA_CHECK(cudaDeviceSynchronize());
    auto* cursor = static_cast<unsigned char*>(raw->storage);
    const auto quantize = [&](const Weight& w) {
        Mxfp8Matrix m;
        m.rows   = w.n;
        m.k      = w.k;
        m.codes  = cursor;
        cursor  += aligned(ops::detail::mxfp8_codes_bytes(w.n, w.k));
        m.scales = cursor;
        cursor  += aligned(ops::detail::mxfp8_scales_bytes(w.n, w.k));
        ops::detail::mxfp8_quantize(w.qdata, w.k, ops::detail::Mxfp8Transform::None, m, stream);
        return m;
    };

    auto muse = std::make_shared<MuseVisionFp8Weights>();
    muse->bytes = total_bytes;
    muse->has_projector = has_proj;
    muse->blocks.reserve(sources.size());
    for (const auto& s : sources) {
        Mxfp8Matrix fc1_m{};
        if (s.fc1) { fc1_m = quantize(*s.fc1); }
        muse->blocks.push_back(MuseVisionFp8Block{
            quantize(*s.query), quantize(*s.key), quantize(*s.value),
            quantize(*s.output), fc1_m, quantize(*s.fc2), s.fc1 != nullptr});
    }
    if (has_proj) {
        for (int idx = 0; idx < 3; ++idx) {
            muse->projector[idx] = quantize(*proj_src[idx]);
        }
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::fprintf(stderr,
                 "engine: Muse-Glimmer vision tower runs MXFP8 (--vision-fp8): %zu layers (fc1_fp8=%d) + %d "
                 "projector linears, %.1f MiB of block-scaled FP8 weights\n",
                 muse->blocks.size(), first.fc1 ? 1 : 0, has_proj ? 3 : 0,
                 static_cast<double>(total_bytes) / (1024.0 * 1024.0));

    std::shared_ptr<VisionFp8Weights> out(raw, [muse](VisionFp8Weights* p) { delete p; });
    const std::lock_guard<std::mutex> lock(registry_mutex());
    registry()[&vision]      = out;
    muse_registry()[&vision] = muse;
    return out;
}

} // namespace

VisionFp8Weights::~VisionFp8Weights() {
    if (storage == nullptr) { return; }
    int current = 0;
    if (cudaGetDevice(&current) == cudaSuccess && current != device) { (void)cudaSetDevice(device); }
    (void)cudaFree(storage);
    if (current != device) { (void)cudaSetDevice(current); }
}

std::shared_ptr<const VisionFp8Weights>
prepare_vision_fp8(const VisionWeights& vision, const VisionGeometry& geometry, cudaStream_t stream) {
    using ops::detail::Mxfp8Matrix;
    if (geometry.muse_glimmer) {
        return prepare_muse_vision_fp8(vision, geometry, stream);
    }
    if (geometry.gemma_version || vision.common.layers.empty()) {
        skip("this model's vision tower has no MXFP8 route");
        return nullptr;
    }
    if (!ops::detail::mxfp8_device_supported()) {
        skip("MXFP8 needs compute capability 10.0 or newer (Blackwell)");
        return nullptr;
    }
    for (const auto& layer : vision.common.layers) {
        if (!device_bf16(layer.qkv) || !device_bf16(layer.output) || !device_bf16(layer.fc1) ||
            !device_bf16(layer.fc2)) {
            skip("the block projections are not device-resident BF16 (a quantized tower, or --offload-vision)");
            return nullptr;
        }
    }
    const auto& first = vision.common.layers.front();
    if (!ops::detail::mxfp8_gemm_available(first.qkv.n, first.qkv.k, 1024, true, false) ||
        !ops::detail::mxfp8_gemm_available(first.output.n, first.output.k, 1024, true, true) ||
        !ops::detail::mxfp8_gemm_available(first.fc1.n, first.fc1.k, 1024, true, false) ||
        !ops::detail::mxfp8_gemm_available(first.fc2.n, first.fc2.k, 1024, true, true)) {
        skip("cuBLASLt offers no MXFP8 algorithm for the tower's projections");
        return nullptr;
    }

    auto out = std::make_shared<VisionFp8Weights>();
    CUDA_CHECK(cudaGetDevice(&out->device));
    const auto size = [](const Weight& w) {
        return aligned(ops::detail::mxfp8_codes_bytes(w.n, w.k)) +
               aligned(ops::detail::mxfp8_scales_bytes(w.n, w.k));
    };
    for (const auto& layer : vision.common.layers) {
        out->bytes += size(layer.qkv) + size(layer.output) + size(layer.fc1) + size(layer.fc2);
    }
    if (const cudaError_t status = cudaMalloc(&out->storage, out->bytes); status != cudaSuccess) {
        (void)cudaGetLastError();
        out->storage = nullptr;
        skip("the MXFP8 copies do not fit in device memory");
        return nullptr;
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    auto* cursor        = static_cast<unsigned char*>(out->storage);
    const auto quantize = [&](const Weight& w) {
        Mxfp8Matrix m;
        m.rows   = w.n;
        m.k      = w.k;
        m.codes  = cursor;
        cursor  += aligned(ops::detail::mxfp8_codes_bytes(w.n, w.k));
        m.scales = cursor;
        cursor  += aligned(ops::detail::mxfp8_scales_bytes(w.n, w.k));
        ops::detail::mxfp8_quantize(w.qdata, w.k, ops::detail::Mxfp8Transform::None, m, stream);
        return m;
    };
    out->blocks.reserve(vision.common.layers.size());
    for (const auto& layer : vision.common.layers) {
        out->blocks.push_back(VisionFp8Block{quantize(layer.qkv), quantize(layer.output),
                                             quantize(layer.fc1), quantize(layer.fc2)});
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::fprintf(stderr,
                 "engine: vision tower block projections run MXFP8 (--vision-fp8): %zu blocks, "
                 "%.1f MiB of block-scaled FP8 weights beside the BF16 ones\n",
                 out->blocks.size(), static_cast<double>(out->bytes) / (1024.0 * 1024.0));
    const std::lock_guard<std::mutex> lock(registry_mutex());
    registry()[&vision] = out;
    return out;
}

std::shared_ptr<const VisionFp8Weights> find_vision_fp8(const VisionWeights* vision) {
    const std::lock_guard<std::mutex> lock(registry_mutex());
    const auto found = registry().find(vision);
    if (found == registry().end()) { return nullptr; }
    auto held = found->second.lock();
    if (!held) { registry().erase(found); }
    return held;
}

std::shared_ptr<const MuseVisionFp8Weights> find_muse_vision_fp8(const VisionWeights* vision) {
    const std::lock_guard<std::mutex> lock(registry_mutex());
    const auto found = muse_registry().find(vision);
    if (found == muse_registry().end()) { return nullptr; }
    auto held = found->second.lock();
    if (!held) { muse_registry().erase(found); }
    return held;
}

} // namespace sinfer::family
