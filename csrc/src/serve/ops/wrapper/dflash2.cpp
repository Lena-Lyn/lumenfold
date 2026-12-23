#include "api/ops/dflash2.h"

#include "core/device.h"
#include "ops/launcher/dflash2.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace sinfer::ops {
namespace {

void require(bool condition, const char* op, const char* what) {
    if (!condition) { throw std::invalid_argument(std::string(op) + ": " + what); }
}

bool matrix(const Tensor& tensor, DType dtype, std::int32_t rows, std::int32_t columns) {
    return tensor.data != nullptr && tensor.dtype == dtype && tensor.ne[0] == rows &&
           tensor.ne[1] == columns && tensor.ne[2] == 1 && tensor.ne[3] == 1 &&
           tensor.is_contiguous();
}

bool overlaps(const Tensor& lhs, const Tensor& rhs) {
    const auto lhs_begin = reinterpret_cast<std::uintptr_t>(lhs.data);
    const auto rhs_begin = reinterpret_cast<std::uintptr_t>(rhs.data);
    return lhs_begin < rhs_begin + rhs.bytes() && rhs_begin < lhs_begin + lhs.bytes();
}

bool aligned16(const void* pointer) { return (reinterpret_cast<std::uintptr_t>(pointer) & 15U) == 0; }

bool nvfp4_fused_head_enabled() noexcept {
    static const bool enabled = [] {
        const char* raw = std::getenv("LUMENFOLD_DFLASH_FUSED_NVFP4_HEAD");
        return !(raw != nullptr && raw[0] == '0' && raw[1] == '\0');
    }();
    return enabled;
}

constexpr bool is_nvfp4_head_qtype(QType qtype) noexcept {
    return qtype == QType::NVFP4 || qtype == QType::NVFP4_A16;
}

struct RegisteredStaticBase {
    int device_id          = -1;
    const void* output_key = nullptr;
    std::vector<std::int32_t> base_ids;
};

std::mutex& static_base_reg_mutex() {
    static std::mutex m;
    return m;
}

std::vector<RegisteredStaticBase>& static_base_reg() {
    static std::vector<RegisteredStaticBase>* v = new std::vector<RegisteredStaticBase>();
    return *v;
}

bool has_registered_static_base(int dev_id, const void* output_key) noexcept {
    if (output_key == nullptr) { return false; }
    const std::lock_guard<std::mutex> lock(static_base_reg_mutex());
    for (const auto& r : static_base_reg()) {
        if (r.device_id == dev_id && r.output_key == output_key && !r.base_ids.empty()) {
            return true;
        }
    }
    return false;
}

bool copy_registered_static_base(int dev_id, const void* output_key,
                                 std::vector<std::int32_t>& out) {
    out.clear();
    if (output_key == nullptr) { return false; }
    const std::lock_guard<std::mutex> lock(static_base_reg_mutex());
    for (const auto& r : static_base_reg()) {
        if (r.device_id == dev_id && r.output_key == output_key && !r.base_ids.empty()) {
            out = r.base_ids;
            return true;
        }
    }
    return false;
}

// Controls NVFP4 DFlash-2 calibrated shortlist (default -1 = AUTO):
//   unset       -> -1 (AUTO: ON with 65536 budget when target registers a calibrated static base,
//                      e.g. muse_glimmer; OFF / full-vocab otherwise)
//   "0"         ->  0 (OFF: full-vocab lossless scan, zero extra shortlist VRAM)
//   "1"         ->  1 (ON: budget 65536 if static base registered, else LUMENFOLD_DFLASH_BASE_ROWS/32768)
//   >=1024      ->  N (ON with N base rows, aligned to 128)
std::int32_t nvfp4_dflash_shortlist_mode() noexcept {
    static const std::int32_t mode = [] {
        const char* raw = std::getenv("LUMENFOLD_NVFP4_DFLASH_SHORTLIST");
        if (raw == nullptr || *raw == '\0') { return std::int32_t{0}; }
        char* end        = nullptr;
        const long value = std::strtol(raw, &end, 10);
        if (end == raw || *end != '\0' || value <= 0) { return std::int32_t{0}; }
        if (value == 1) { return std::int32_t{1}; }
        return static_cast<std::int32_t>(std::max<long>(1024L, value));
    }();
    return mode;
}

// Dynamic context ring for NVFP4 shortlist defaults OFF (0) so row_ids is 100% immutable after
// model load: zero cross-request state leak, 100% T=0 r1==r2 bit-determinism, 6/6 prefix-cache
// exactness, and zero per-round append/upload overhead. Set LUMENFOLD_NVFP4_DFLASH_SHORTLIST_RING=1
// to opt into the 4096-row dynamic ring.
bool nvfp4_dflash_shortlist_ring_enabled() noexcept {
    static const bool enabled = [] {
        const char* raw = std::getenv("LUMENFOLD_NVFP4_DFLASH_SHORTLIST_RING");
        return raw != nullptr && raw[0] != '\0' && raw[0] != '0';
    }();
    return enabled;
}

// Load-time contiguous BlockScaleK16M128x4 packing of the immutable static NVFP4 shortlist
// (eliminates scattered 128-row scale-tile overread -> full 1,600+ GB/s streaming HBM speed).
// Default ON (1) when ring_rows == 0; set LUMENFOLD_NVFP4_DFLASH_SHORTLIST_PACK=0 to disable.
bool nvfp4_dflash_shortlist_pack_enabled() noexcept {
    static const bool enabled = [] {
        const char* raw = std::getenv("LUMENFOLD_NVFP4_DFLASH_SHORTLIST_PACK");
        return !(raw != nullptr && raw[0] == '0' && raw[1] == '\0');
    }();
    return enabled;
}

bool use_shortlist_for_head(const Weight& head, const Tensor* base_token_ids) noexcept {
    if (!is_nvfp4_head_qtype(head.qtype)) { return base_token_ids != nullptr; }
    const std::int32_t mode = nvfp4_dflash_shortlist_mode();
    if (mode == 0) { return false; }
    if (mode > 0) { return true; }
    if (head.qdata == nullptr) { return false; }
    int dev_id = 0;
    if (cudaGetDevice(&dev_id) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    return has_registered_static_base(dev_id, head.qdata);
}

std::int32_t nvfp4_head_topk_max_cols_for(const Weight& head) noexcept {
    static const std::int32_t env_override = []() -> std::int32_t {
        const char* raw = std::getenv("LUMENFOLD_DFLASH_HEAD_TOPK_MAX_COLS");
        if (raw == nullptr || *raw == '\0') { return -1; }
        char* end        = nullptr;
        const long value = std::strtol(raw, &end, 10);
        if (end == raw || *end != '\0') { return -1; }
        return static_cast<std::int32_t>(std::clamp<long>(value, 16L, 256L));
    }();
    if (env_override > 0) { return env_override; }
    // Full 202K NVFP4 output_head (~757 MB) is fastest on fused A16 TileTokens=16 at cols<=16
    // (B=1 k=15, B=2 k=7); cols>=17 (B=2 k=15 -> 30, B=4 k=15 -> 60, B=8 k=7 -> 56) avoids
    // 2x full-head A16 reads by routing to single-pass W4A4 cuBLASLt GEMM.
    // Allow up to 64 cols on the fused A16 path only when a <=65536 NVFP4 shortlist is active.
    const std::int32_t mode = nvfp4_dflash_shortlist_mode();
    const bool small_shortlist =
        use_shortlist_for_head(head, nullptr) && mode != 0 && mode <= 65536;
    return small_shortlist ? std::int32_t{64} : std::int32_t{16};
}

bool valid_fused_nvfp4_head_weight(const Weight& head) noexcept {
    return nvfp4_fused_head_enabled() && is_nvfp4_head_qtype(head.qtype) &&
           head.layout == QuantLayout::BlockScaleK16M128x4 &&
           head.scale_dtype == DType::FP8_E4M3FN && head.group_size == 16 &&
           head.qdata != nullptr && head.scales != nullptr && head.n > 0 &&
           (head.n % 128) == 0 && (head.k == 6656 || head.k == 4096) &&
           head.padded_shape[0] == head.n && head.padded_shape[1] == head.k &&
           head.weight_scale_divisor > 0.0F;
}

bool valid_fused_head_weight(const Weight& head) noexcept {
    if (valid_fused_nvfp4_head_weight(head)) { return true; }
    if (head.qdata == nullptr || head.scales == nullptr || head.n <= 0 || head.k <= 0 ||
        head.padded_shape[1] != head.k || (head.k % 512) != 0) {
        return false;
    }
    if ((head.qtype == QType::W8G32_F16S || head.qtype == QType::Q4G64_F16S) &&
        head.layout == QuantLayout::RowSplit) {
        return true;
    }
    return head.qtype == QType::FP8_E4M3FN_ROW_BF16S && head.layout == QuantLayout::RowScale &&
           head.scale_dtype == DType::BF16 && head.group == head.k;
}

} // namespace

void dflash_conv(const Tensor& input, const Tensor& dynamic, const Tensor& base,
                 std::int32_t stage, std::int32_t width, const Tensor* residual, Tensor& out,
                 cudaStream_t stream) {
    constexpr const char* op = "dflash_conv";
    const std::int32_t hidden  = input.ne[0];
    const std::int32_t columns = input.ne[1];
    require(hidden > 0 && columns > 0 && matrix(input, DType::BF16, hidden, columns), op,
            "input must be a contiguous BF16 [H, columns] matrix");
    require(width > 0 && columns % width == 0, op, "columns must be whole blocks of `width` rows");
    require(stage == 0 || stage == 1, op, "stage is 0 (before the sublayer) or 1 (after it)");
    require(dynamic.ne[0] > 0 && dynamic.ne[0] % 4 == 0 &&
                matrix(dynamic, DType::BF16, dynamic.ne[0], columns), op,
            "dynamic must be a contiguous BF16 [4*G, columns] matrix");
    const std::int32_t groups = dynamic.ne[0] / 4;
    require(hidden % groups == 0 && (hidden / groups) % 8 == 0, op,
            "each channel group must be a whole multiple of 8 channels");
    require(base.data != nullptr && base.dtype == DType::BF16 && base.ne[0] == hidden &&
                base.ne[1] == 2 && base.ne[2] == 2 && base.ne[3] == 1 && base.is_contiguous(), op,
            "base must be a contiguous BF16 [H, 2 taps, 2 stages] tensor");
    require(matrix(out, DType::BF16, hidden, columns), op, "out must match input");
    require(residual == nullptr || matrix(*residual, DType::BF16, hidden, columns), op,
            "residual must match input");
    require(!overlaps(input, out) && !overlaps(dynamic, out) && !overlaps(base, out), op,
            "out must not overlap its convolution's operands");
    require(residual == nullptr || residual->data == out.data || !overlaps(*residual, out), op,
            "residual is either out itself or apart from it");
    require(aligned16(input.data) && aligned16(base.data) && aligned16(out.data) &&
                (residual == nullptr || aligned16(residual->data)), op,
            "operands must be 16-byte aligned");
    detail::dflash_conv_launch(input, dynamic, base, stage, width, residual, out, groups, stream);
}

void dflash_select_top_k(const Tensor& logits, std::int32_t domain, Tensor& ids, Tensor& values,
                         cudaStream_t stream) {
    constexpr const char* op = "dflash_select_top_k";
    const std::int32_t k       = ids.ne[0];
    const std::int32_t columns = ids.ne[1];
    require(k >= 1 && k <= 32, op, "K must be 1..32");
    require(columns > 0 && matrix(logits, DType::BF16, logits.ne[0], columns), op,
            "logits must be a contiguous BF16 [R, columns] matrix");
    require(domain >= 1 && domain <= logits.ne[0], op, "domain must be 1..R");
    require(matrix(ids, DType::I32, k, columns), op, "ids must be a contiguous I32 [K, columns] matrix");
    require(matrix(values, DType::FP32, k, columns), op,
            "values must be a contiguous F32 [K, columns] matrix");
    require(!overlaps(ids, values) && !overlaps(logits, ids) && !overlaps(logits, values), op,
            "outputs must not overlap");
    require(aligned16(logits.data), op, "logits must be 16-byte aligned");
    detail::dflash_select_top_k_launch(logits, domain, ids, values, stream);
}

namespace detail {
bool dflash_shortlist_q4_lookup(const Weight& head, const Tensor* row_ids, std::int32_t domain,
                                const void*& out_codes, const void*& out_scales,
                                std::int32_t& out_rows, std::int32_t& out_padded_k) noexcept;
bool dflash_shortlist_packed_nvfp4_lookup(const Weight& head, const Tensor* row_ids,
                                          std::int32_t domain, const Weight*& out_packed_head,
                                          const std::int32_t*& out_remap) noexcept;
} // namespace detail

void dflash_select_top_k_fused(const Tensor& hidden, const Weight& head, const Tensor* row_ids,
                               std::int32_t domain, Tensor& ids, Tensor& values,
                               const Tensor& scratch, cudaStream_t stream) {
    constexpr const char* op = "dflash_select_top_k_fused";
    const std::int32_t k       = ids.ne[0];
    const std::int32_t columns = ids.ne[1];
    require(k >= 1 && k <= 32, op, "K must be 1..32");
    require(columns > 0 && matrix(hidden, DType::BF16, head.k, columns), op,
            "hidden must be a contiguous BF16 [K, columns] matrix");
    require(valid_fused_head_weight(head), op,
            "head must be W8G32_F16S/Q4G64_F16S RowSplit, FP8_E4M3FN_ROW_BF16S RowScale, "
            "or supported NVFP4 BlockScaleK16M128x4 weight");
    require(domain >= 1 && (row_ids != nullptr || domain <= head.n), op,
            "domain is out of range");
    if (row_ids != nullptr) {
        require(row_ids->data != nullptr && row_ids->dtype == DType::I32 &&
                    row_ids->ne[0] >= domain && row_ids->ne[1] == 1 && row_ids->is_contiguous(),
                op, "row_ids must be a contiguous I32 [>=domain] vector");
    }
    require(matrix(ids, DType::I32, k, columns), op, "ids must be a contiguous I32 [K, columns] matrix");
    require(matrix(values, DType::FP32, k, columns), op,
            "values must be a contiguous F32 [K, columns] matrix");
    require(!overlaps(ids, values) && !overlaps(hidden, ids) && !overlaps(hidden, values), op,
            "outputs must not overlap");
    require(aligned16(hidden.data) && aligned16(head.qdata) && aligned16(head.scales), op,
            "operands must be 16-byte aligned");
    const void* q4_codes     = nullptr;
    const void* q4_scales    = nullptr;
    std::int32_t q4_rows     = 0;
    std::int32_t q4_padded_k = 0;
    if (head.qtype == QType::W8G32_F16S && row_ids != nullptr &&
        detail::dflash_shortlist_q4_lookup(head, row_ids, domain, q4_codes, q4_scales, q4_rows,
                                           q4_padded_k)) {
    }
    const Weight* packed_nvfp4_head        = nullptr;
    const std::int32_t* packed_nvfp4_remap = nullptr;
    if (is_nvfp4_head_qtype(head.qtype) && row_ids != nullptr) {
        (void)detail::dflash_shortlist_packed_nvfp4_lookup(
            head, row_ids, domain, packed_nvfp4_head, packed_nvfp4_remap);
    }
    detail::dflash_fused_head_top_k_launch(hidden, head, row_ids, domain, ids, values, scratch,
                                           stream, q4_codes, q4_scales, q4_rows, q4_padded_k,
                                           packed_nvfp4_head, packed_nvfp4_remap);
}

namespace detail {
namespace {

// Dynamic shortlist ring for fused draft head (adapted from basalt Dflash2CtxRows / Dflash2VocabMap, MIT).
struct ShortlistCtxRing {
    static constexpr std::int64_t kDefaultRows       = 1024;
    static constexpr std::int64_t kDefaultPromptRows = 768;
    static constexpr std::int64_t kNvfp4Rows         = 4096;
    static constexpr std::int64_t kNvfp4PromptRows   = 3072;
    std::int64_t kRows       = kDefaultRows;
    std::int64_t kPromptRows = kDefaultPromptRows;

    struct Upload {
        std::int64_t first[2] = {0, 0};
        std::int64_t n[2]     = {0, 0};
        int spans             = 0;
        std::int64_t upto     = 0;
    };

    std::vector<std::uint8_t> scored;
    std::vector<std::int32_t> ring;
    std::int64_t at   = 0;
    std::int64_t sent = 0;
    bool busy         = false;

    void reset(std::int32_t token_domain, const std::int32_t* base, std::int64_t n_base,
               std::int64_t ring_rows = kDefaultRows, std::int64_t prompt_rows = kDefaultPromptRows) {
        kRows       = ring_rows;
        kPromptRows = prompt_rows;
        scored.assign(static_cast<std::size_t>(std::max<std::int32_t>(token_domain, 1)), 0U);
        for (std::int64_t i = 0; i < n_base; ++i) {
            const std::int32_t t = base[i];
            if (t >= 0 && static_cast<std::size_t>(t) < scored.size()) {
                scored[static_cast<std::size_t>(t)] = 1U;
            }
        }
        ring.assign(static_cast<std::size_t>(kRows), -1);
        at   = 0;
        sent = 0;
        busy = false;
    }

    void note(std::int32_t t) noexcept {
        if (t < 0 || static_cast<std::size_t>(t) >= scored.size() ||
            scored[static_cast<std::size_t>(t)] != 0U) {
            return;
        }
        std::int32_t& slot = ring[static_cast<std::size_t>(at % kRows)];
        if (slot >= 0 && static_cast<std::size_t>(slot) < scored.size()) {
            scored[static_cast<std::size_t>(slot)] = 0U;
        }
        slot                                = t;
        scored[static_cast<std::size_t>(t)] = 2U;
        ++at;
    }

    void note_prompt(const std::int32_t* ids, std::size_t n) noexcept {
        if (ids == nullptr || n == 0 || scored.empty()) { return; }
        std::size_t from          = 0;
        std::int64_t distinct     = 0;
        const std::size_t nv      = scored.size();
        for (std::size_t rev = n; rev > 0; --rev) {
            const std::size_t i  = rev - 1;
            const std::int32_t t = ids[i];
            if (t < 0 || static_cast<std::size_t>(t) >= nv ||
                scored[static_cast<std::size_t>(t)] != 0U) {
                continue;
            }
            if (distinct == kPromptRows) {
                from = i + 1;
                break;
            }
            scored[static_cast<std::size_t>(t)] = 3U;
            ++distinct;
        }
        for (std::size_t i = from; i < n; ++i) {
            const std::int32_t t = ids[i];
            if (t < 0 || static_cast<std::size_t>(t) >= nv ||
                scored[static_cast<std::size_t>(t)] != 3U) {
                continue;
            }
            scored[static_cast<std::size_t>(t)] = 0U;
            note(t);
        }
    }

    Upload stage(std::int32_t* host_stage) {
        Upload u;
        const std::int64_t n = std::min(at - sent, kRows);
        if (busy || n <= 0) { return u; }
        const std::int64_t first = (at - n) % kRows;
        const std::int64_t n1    = std::min(n, kRows - first);
        u.first[0]               = first;
        u.n[0]                   = n1;
        u.spans                  = 1;
        if (n > n1) {
            u.n[1]  = n - n1;
            u.spans = 2;
        }
        for (int s = 0; s < u.spans; ++s) {
            std::copy(ring.begin() + static_cast<std::ptrdiff_t>(u.first[s]),
                      ring.begin() + static_cast<std::ptrdiff_t>(u.first[s] + u.n[s]),
                      host_stage + u.first[s]);
        }
        u.upto = at;
        busy   = true;
        return u;
    }

    void sent_upload(const Upload& u) noexcept { sent = std::max(sent, u.upto); }
    void released() noexcept { busy = false; }
};

struct ShortlistEntry {
    int device_id               = -1;
    const void* output_head_key = nullptr;
    const void* base_ids_key    = nullptr;
    std::int32_t token_domain   = 0;
    std::int32_t n_base         = 0;
    std::int32_t n_rows         = 0;
    std::int32_t ring_rows      = static_cast<std::int32_t>(ShortlistCtxRing::kDefaultRows);
    std::int32_t prompt_rows    = static_cast<std::int32_t>(ShortlistCtxRing::kDefaultPromptRows);
    std::int32_t max_k          = 0;
    std::int32_t max_columns    = 0;
    void* row_ids_dev           = nullptr;
    Tensor row_ids_tensor;
    void* d_base_bits           = nullptr;
    void* d_ring_cursor         = nullptr;
    void* d_prompt_stage        = nullptr;
    void* scratch_dev           = nullptr;
    Tensor scratch_tensor;
    const void* q4_base_codes   = nullptr;
    const void* q4_base_scales  = nullptr;
    std::int32_t q4_base_rows     = 0;
    std::int32_t q4_base_padded_k = 0;
    bool q4_base_owned          = false;
    void* packed_nvfp4_codes    = nullptr;
    void* packed_nvfp4_scales   = nullptr;
    Weight packed_nvfp4_head{};
    bool packed_nvfp4_ready     = false;
    bool prefix_identity        = false;
    std::int32_t k_head           = 0;
    std::int32_t padded_k_head    = 0;
    std::vector<void*> retired_scratch;
    std::int32_t* h_stage[2]    = {nullptr, nullptr};
    cudaEvent_t stage_done[2]   = {nullptr, nullptr};
    bool stage_pending[2]       = {false, false};
    int stage_slot              = 0;
    cudaStream_t last_stream    = nullptr;
    std::mutex ctx_mu;
    ShortlistCtxRing ctx;
    std::vector<std::int32_t> pending_tokens;
    std::atomic<bool> has_pending_uploads{false};
};

inline std::atomic<std::int64_t> g_shortlist_pending_uploads{0};
inline std::atomic<std::uint64_t> g_shortlist_epoch{1};

void free_shortlist_entry(ShortlistEntry& entry) noexcept {
    int cur = -1;
    if (cudaGetDevice(&cur) != cudaSuccess) {
        (void)cudaGetLastError();
        return;
    }
    if (cur != entry.device_id && cudaSetDevice(entry.device_id) != cudaSuccess) {
        (void)cudaGetLastError();
        return;
    }
    for (int i = 0; i < 2; ++i) {
        if (entry.stage_done[i] != nullptr) { (void)cudaEventDestroy(entry.stage_done[i]); }
        if (entry.h_stage[i] != nullptr) { (void)cudaFreeHost(entry.h_stage[i]); }
    }
    if (entry.row_ids_dev != nullptr) { (void)cudaFree(entry.row_ids_dev); }
    if (entry.d_base_bits != nullptr) { (void)cudaFree(entry.d_base_bits); }
    if (entry.d_ring_cursor != nullptr) { (void)cudaFree(entry.d_ring_cursor); }
    if (entry.d_prompt_stage != nullptr) { (void)cudaFree(entry.d_prompt_stage); }
    if (entry.scratch_dev != nullptr) { (void)cudaFree(entry.scratch_dev); }
    if (entry.q4_base_owned) {
        if (entry.q4_base_codes != nullptr) {
            (void)cudaFree(const_cast<void*>(entry.q4_base_codes));
        }
        if (entry.q4_base_scales != nullptr) {
            (void)cudaFree(const_cast<void*>(entry.q4_base_scales));
        }
    }
    if (entry.packed_nvfp4_codes != nullptr) { (void)cudaFree(entry.packed_nvfp4_codes); }
    if (entry.packed_nvfp4_scales != nullptr) { (void)cudaFree(entry.packed_nvfp4_scales); }
    for (void* old_scratch : entry.retired_scratch) {
        if (old_scratch != nullptr) { (void)cudaFree(old_scratch); }
    }
    if (cur != entry.device_id) { (void)cudaSetDevice(cur); }
}

struct ShortlistRegistry {
    std::mutex mu;
    std::vector<std::unique_ptr<ShortlistEntry>> entries;

    ~ShortlistRegistry() {
        for (const auto& entry : entries) {
            if (entry) { free_shortlist_entry(*entry); }
        }
    }
};

ShortlistRegistry& shortlist_registry() {
    static ShortlistRegistry* r = new ShortlistRegistry();
    return *r;
}

struct RegisteredQ4Head {
    int device_id           = -1;
    const void* output_key  = nullptr;
    const void* base_key    = nullptr;
    Weight q4_head{};
};

std::mutex& q4_head_reg_mutex() {
    static std::mutex m;
    return m;
}

std::vector<RegisteredQ4Head>& q4_head_reg() {
    static std::vector<RegisteredQ4Head>* v = new std::vector<RegisteredQ4Head>();
    return *v;
}

bool lookup_registered_q4_head(int dev_id, const void* output_key, const void* base_key,
                               Weight& out) noexcept {
    const std::lock_guard<std::mutex> lock(q4_head_reg_mutex());
    for (const auto& r : q4_head_reg()) {
        if (r.device_id == dev_id && r.output_key == output_key && r.base_key == base_key) {
            out = r.q4_head;
            return true;
        }
    }
    return false;
}

void attach_shortlist_q4(ShortlistEntry& entry, const Weight& output_head) {
    if (entry.q4_base_codes != nullptr || entry.n_base < 4096 || entry.row_ids_dev == nullptr ||
        output_head.qtype != QType::W8G32_F16S) {
        return;
    }
    const std::int32_t q4_rows = (entry.n_base / 128) * 128;
    const std::int32_t pk      = output_head.padded_shape[1];
    Weight reg_q4{};
    if (entry.prefix_identity &&
        lookup_registered_q4_head(entry.device_id, entry.output_head_key, entry.base_ids_key,
                                  reg_q4) &&
        reg_q4.qdata != nullptr && reg_q4.scales != nullptr &&
        reg_q4.qtype == QType::Q4G64_F16S && reg_q4.layout == QuantLayout::RowSplit &&
        reg_q4.k == output_head.k && reg_q4.padded_shape[1] == pk && q4_rows <= reg_q4.n &&
        ((reinterpret_cast<std::uintptr_t>(reg_q4.qdata) |
          reinterpret_cast<std::uintptr_t>(reg_q4.scales)) &
         15U) == 0U) {
        entry.q4_base_codes    = reg_q4.qdata;
        entry.q4_base_scales   = reg_q4.scales;
        entry.q4_base_rows     = q4_rows;
        entry.q4_base_padded_k = pk;
        entry.q4_base_owned    = false;
        return;
    }
    const std::size_t code_bytes =
        static_cast<std::size_t>(q4_rows) * static_cast<std::size_t>(pk >> 1);
    const std::size_t scale_bytes =
        static_cast<std::size_t>(q4_rows) * static_cast<std::size_t>(pk >> 6) * 2U;
    void* d_codes  = nullptr;
    void* d_scales = nullptr;
    if (cudaMalloc(&d_codes, code_bytes) != cudaSuccess) {
        (void)cudaGetLastError();
        return;
    }
    if (cudaMalloc(&d_scales, scale_bytes) != cudaSuccess) {
        (void)cudaGetLastError();
        (void)cudaFree(d_codes);
        return;
    }
    dflash_quantize_shortlist_q4_launch(output_head, static_cast<const std::int32_t*>(entry.row_ids_dev),
                                        q4_rows, d_codes, d_scales, pk, nullptr);
    CUDA_CHECK(cudaStreamSynchronize(nullptr));
    entry.q4_base_codes    = d_codes;
    entry.q4_base_scales   = d_scales;
    entry.q4_base_rows     = q4_rows;
    entry.q4_base_padded_k = pk;
    entry.q4_base_owned    = true;
}

} // namespace

bool dflash_shortlist_packed_nvfp4_lookup(const Weight& head, const Tensor* row_ids,
                                          std::int32_t domain, const Weight*& out_packed_head,
                                          const std::int32_t*& out_remap) noexcept {
    if (head.qdata == nullptr || row_ids == nullptr || row_ids->data == nullptr) { return false; }
    int dev_id = 0;
    if (cudaGetDevice(&dev_id) != cudaSuccess) { return false; }
    auto& reg = shortlist_registry();
    std::lock_guard<std::mutex> lock(reg.mu);
    for (const auto& entry : reg.entries) {
        if (entry && entry->device_id == dev_id && entry->output_head_key == head.qdata &&
            entry->row_ids_dev == row_ids->data && entry->n_rows == domain &&
            entry->packed_nvfp4_ready) {
            out_packed_head = &entry->packed_nvfp4_head;
            out_remap       = static_cast<const std::int32_t*>(entry->row_ids_dev);
            return true;
        }
    }
    return false;
}

bool dflash_shortlist_q4_lookup(const Weight& head, const Tensor* row_ids, std::int32_t domain,
                                const void*& out_codes, const void*& out_scales,
                                std::int32_t& out_rows, std::int32_t& out_padded_k) noexcept {
    if (head.qdata == nullptr || row_ids == nullptr || row_ids->data == nullptr) { return false; }
    int dev_id = 0;
    if (cudaGetDevice(&dev_id) != cudaSuccess) { return false; }
    auto& reg = shortlist_registry();
    std::lock_guard<std::mutex> lock(reg.mu);
    for (const auto& entry : reg.entries) {
        if (entry && entry->device_id == dev_id && entry->output_head_key == head.qdata &&
            entry->row_ids_dev == row_ids->data && entry->n_rows == domain &&
            entry->q4_base_codes != nullptr && entry->q4_base_rows > 0) {
            out_codes    = entry->q4_base_codes;
            out_scales   = entry->q4_base_scales;
            out_rows     = entry->q4_base_rows;
            out_padded_k = entry->q4_base_padded_k;
            return true;
        }
    }
    return false;
}

bool dflash_fused_head_supported(const Weight& head, std::int32_t k,
                                 std::int32_t columns) noexcept {
    static const bool enabled = [] {
        const char* raw = std::getenv("LUMENFOLD_DFLASH_FUSED_HEAD");
        return !(raw != nullptr && raw[0] == '0' && raw[1] == '\0');
    }();
    if (!enabled || !valid_fused_head_weight(head) || k < 1 || k > 32 || columns < 1) {
        return false;
    }
    if (is_nvfp4_head_qtype(head.qtype) && columns > nvfp4_head_topk_max_cols_for(head)) {
        return false;
    }
    return ((reinterpret_cast<std::uintptr_t>(head.qdata) |
             reinterpret_cast<std::uintptr_t>(head.scales)) &
            15U) == 0U;
}

void dflash_shortlist_register_static_base(const Weight& output_head,
                                           std::vector<std::int32_t> base_ids) {
    if (output_head.qdata == nullptr || base_ids.empty()) { return; }
    int dev_id = 0;
    if (cudaGetDevice(&dev_id) != cudaSuccess) {
        (void)cudaGetLastError();
        return;
    }
    {
        const std::lock_guard<std::mutex> lock(static_base_reg_mutex());
        for (auto& r : static_base_reg()) {
            if (r.device_id == dev_id && r.output_key == output_head.qdata) {
                r.base_ids = std::move(base_ids);
                g_shortlist_epoch.fetch_add(1, std::memory_order_release);
                return;
            }
        }
        static_base_reg().push_back(
            RegisteredStaticBase{dev_id, output_head.qdata, std::move(base_ids)});
    }
    g_shortlist_epoch.fetch_add(1, std::memory_order_release);
}

bool dflash_shortlist_active(const Weight& output_head,
                             const Tensor* base_token_ids) noexcept {
    if (output_head.qdata == nullptr) { return false; }
    return use_shortlist_for_head(output_head, base_token_ids);
}

void dflash_shortlist_register_q4_head(const Weight& output_head, const Tensor* base_token_ids,
                                       const Weight& q4_head) noexcept {
    if (output_head.qdata == nullptr || q4_head.qdata == nullptr) { return; }
    int dev_id = 0;
    if (cudaGetDevice(&dev_id) != cudaSuccess) {
        (void)cudaGetLastError();
        return;
    }
    const void* base_key = base_token_ids != nullptr ? base_token_ids->data : nullptr;
    const std::lock_guard<std::mutex> lock(q4_head_reg_mutex());
    for (auto& r : q4_head_reg()) {
        if (r.device_id == dev_id && r.output_key == output_head.qdata && r.base_key == base_key) {
            r.q4_head = q4_head;
            return;
        }
    }
    q4_head_reg().push_back(RegisteredQ4Head{dev_id, output_head.qdata, base_key, q4_head});
}

bool dflash_shortlist_prepare(const Weight& output_head, const Tensor* base_token_ids,
                              std::int32_t token_domain, std::int32_t max_columns,
                              std::int32_t selector_top_k) {
    const std::int32_t prep_cols =
        is_nvfp4_head_qtype(output_head.qtype)
            ? std::min(std::max(max_columns, 1), nvfp4_head_topk_max_cols_for(output_head))
            : std::max(max_columns, 1);
    if (!dflash_fused_head_supported(output_head, selector_top_k, prep_cols) ||
        token_domain <= 0 || token_domain > output_head.n) {
        return false;
    }
    if (base_token_ids != nullptr &&
        (base_token_ids->data == nullptr || base_token_ids->dtype != DType::I32 ||
         base_token_ids->ne[0] <= 0 || !base_token_ids->is_contiguous())) {
        return false;
    }
    dflash_fused_head_top_k_prepare_attrs();

    int dev_id = 0;
    if (cudaGetDevice(&dev_id) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    const bool use_shortlist = use_shortlist_for_head(output_head, base_token_ids);
    const void* base_key = (base_token_ids != nullptr && use_shortlist) ? base_token_ids->data
                                                                        : nullptr;
    const std::int32_t norm_k   = selector_top_k <= 16 ? 16 : 32;
    const std::int32_t cols_cap = std::max(max_columns, 1);

    struct TlsShortlistPrepared {
        std::uint64_t epoch     = 0;
        int dev_id              = -1;
        const void* head_qdata  = nullptr;
        const void* base_key    = nullptr;
        std::int32_t max_k      = 0;
        std::int32_t max_cols   = 0;
    };
    const std::uint64_t cur_epoch = g_shortlist_epoch.load(std::memory_order_acquire);
    thread_local TlsShortlistPrepared tls_prep{};
    if (tls_prep.epoch == cur_epoch && tls_prep.dev_id == dev_id &&
        tls_prep.head_qdata == output_head.qdata && tls_prep.base_key == base_key &&
        tls_prep.max_k >= norm_k && tls_prep.max_cols >= cols_cap) {
        return true;
    }

    auto& reg = shortlist_registry();
    std::lock_guard<std::mutex> lock(reg.mu);
    ShortlistEntry* entry = nullptr;
    for (const auto& existing : reg.entries) {
        if (existing && existing->device_id == dev_id &&
            existing->output_head_key == output_head.qdata &&
            existing->base_ids_key == base_key) {
            entry = existing.get();
            break;
        }
    }

    if (entry != nullptr && entry->max_k >= norm_k && entry->max_columns >= cols_cap &&
        entry->scratch_dev != nullptr) {
        attach_shortlist_q4(*entry, output_head);
        tls_prep = {cur_epoch, dev_id, output_head.qdata, base_key, entry->max_k,
                    entry->max_columns};
        return true;
    }

    if (entry == nullptr) {
        auto built            = std::make_unique<ShortlistEntry>();
        built->device_id      = dev_id;
        built->output_head_key = output_head.qdata;
        built->base_ids_key   = base_key;
        built->token_domain   = token_domain;
        built->k_head         = output_head.k;
        built->padded_k_head  = output_head.padded_shape[1];
        if (use_shortlist) {
            static const std::int32_t max_base_rows = [] {
                const char* raw = std::getenv("LUMENFOLD_DFLASH_BASE_ROWS");
                if (raw == nullptr || *raw == '\0') { return 32768; }
                return std::atoi(raw);
            }();
            std::vector<std::int32_t> unique_base;
            bool prefix_identity = true;
            if (base_token_ids != nullptr) {
                const std::int32_t raw_count = base_token_ids->ne[0];
                std::vector<std::int32_t> raw_ids(static_cast<std::size_t>(raw_count));
                CUDA_CHECK(cudaMemcpy(raw_ids.data(), base_token_ids->data,
                                      static_cast<std::size_t>(raw_count) * sizeof(std::int32_t),
                                      cudaMemcpyDeviceToHost));
                std::vector<std::uint8_t> seen(static_cast<std::size_t>(token_domain), 0U);
                unique_base.reserve(static_cast<std::size_t>(raw_count));
                for (std::int32_t idx = 0; idx < raw_count; ++idx) {
                    const std::int32_t id = raw_ids[static_cast<std::size_t>(idx)];
                    if (id >= 0 && id < token_domain && seen[static_cast<std::size_t>(id)] == 0U) {
                        if (static_cast<std::int32_t>(unique_base.size()) != idx) {
                            prefix_identity = false;
                        }
                        seen[static_cast<std::size_t>(id)] = 1U;
                        unique_base.push_back(id);
                    }
                }
                if (unique_base.empty()) { return false; }
                if (max_base_rows > 0 &&
                    unique_base.size() > static_cast<std::size_t>(max_base_rows)) {
                    unique_base.resize(static_cast<std::size_t>(max_base_rows));
                }
            } else {
                const bool nvfp4_head = is_nvfp4_head_qtype(output_head.qtype);
                const bool nvfp4_ring = nvfp4_head && nvfp4_dflash_shortlist_ring_enabled();
                const std::int32_t ring_cap = static_cast<std::int32_t>(
                    nvfp4_head ? (nvfp4_ring ? ShortlistCtxRing::kNvfp4Rows : 0)
                               : ShortlistCtxRing::kDefaultRows);
                const std::int32_t mode = nvfp4_dflash_shortlist_mode();
                std::vector<std::int32_t> reg_base;
                if (copy_registered_static_base(dev_id, output_head.qdata, reg_base) &&
                    !reg_base.empty()) {
                    constexpr std::int32_t kDefaultCalibratedBudget = 65536;
                    std::int32_t budget =
                        (mode >= 1024) ? mode : kDefaultCalibratedBudget;
                    const std::int32_t max_budget =
                        std::max<std::int32_t>(0, token_domain - ring_cap - 128);
                    budget = std::min<std::int32_t>(
                        budget, std::min<std::int32_t>(static_cast<std::int32_t>(reg_base.size()),
                                                       max_budget));
                    budget = (budget / 128) * 128;
                    if (budget >= 1024) {
                        std::vector<std::uint8_t> seen(static_cast<std::size_t>(token_domain), 0U);
                        unique_base.reserve(static_cast<std::size_t>(budget));
                        for (const std::int32_t id : reg_base) {
                            if (static_cast<std::int32_t>(unique_base.size()) >= budget) { break; }
                            if (id >= 0 && id < token_domain &&
                                seen[static_cast<std::size_t>(id)] == 0U) {
                                seen[static_cast<std::size_t>(id)] = 1U;
                                unique_base.push_back(id);
                            }
                        }
                        unique_base.resize((unique_base.size() / 128U) * 128U);
                        // Sort ascending for maximal 128-row scale-tile & HBM locality.
                        std::sort(unique_base.begin(), unique_base.end());
                        prefix_identity = false;
                    }
                } else {
                    std::int32_t prefix_n =
                        (mode >= 1024) ? mode : (max_base_rows > 0 ? max_base_rows : 32768);
                    prefix_n = std::min(prefix_n, token_domain);
                    prefix_n = (prefix_n / 128) * 128;
                    const std::int32_t tail_begin =
                        (token_domain > 200000 && prefix_n < 200000) ? 200000 : token_domain;
                    const std::int32_t tail_end =
                        (tail_begin < token_domain) ? std::min(token_domain, 200256) : token_domain;
                    const std::int64_t planned_base =
                        static_cast<std::int64_t>(prefix_n) + (tail_end - tail_begin);
                    const std::int64_t planned_rows =
                        ((planned_base + ring_cap + 127) / 128) * 128;
                    if (prefix_n > 0 && planned_rows < token_domain) {
                        unique_base.reserve(static_cast<std::size_t>(planned_base));
                        for (std::int32_t id = 0; id < prefix_n; ++id) { unique_base.push_back(id); }
                        for (std::int32_t id = tail_begin; id < tail_end; ++id) {
                            unique_base.push_back(id);
                        }
                        prefix_identity = (tail_begin == tail_end);
                    }
                }
            }
            if (unique_base.empty()) {
                built->n_rows = token_domain;
            } else {
            const bool nvfp4_head = is_nvfp4_head_qtype(output_head.qtype);
            const bool nvfp4_ring = nvfp4_head && nvfp4_dflash_shortlist_ring_enabled();
            built->ring_rows = static_cast<std::int32_t>(
                nvfp4_head ? (nvfp4_ring ? ShortlistCtxRing::kNvfp4Rows : 0)
                           : ShortlistCtxRing::kDefaultRows);
            built->prompt_rows = static_cast<std::int32_t>(
                nvfp4_head ? (nvfp4_ring ? ShortlistCtxRing::kNvfp4PromptRows : 0)
                           : ShortlistCtxRing::kDefaultPromptRows);
            built->prefix_identity = prefix_identity;
            const std::int64_t n_base = static_cast<std::int64_t>(unique_base.size());
            const std::int64_t n_rows =
                ((n_base + built->ring_rows + 127) / 128) * 128;
            built->n_base = static_cast<std::int32_t>(n_base);
            built->n_rows = static_cast<std::int32_t>(n_rows);
            CUDA_CHECK(cudaMalloc(&built->row_ids_dev,
                                  static_cast<std::size_t>(n_rows) * sizeof(std::int32_t)));
            CUDA_CHECK(cudaMemcpy(built->row_ids_dev, unique_base.data(),
                                  static_cast<std::size_t>(n_base) * sizeof(std::int32_t),
                                  cudaMemcpyHostToDevice));
            if (n_rows > n_base) {
                CUDA_CHECK(cudaMemset(
                    static_cast<std::int32_t*>(built->row_ids_dev) + n_base, 0xff,
                    static_cast<std::size_t>(n_rows - n_base) * sizeof(std::int32_t)));
            }
            built->row_ids_tensor =
                Tensor(built->row_ids_dev, DType::I32, {built->n_rows});
            if (built->ring_rows > 0) {
                const std::size_t bitset_words = static_cast<std::size_t>((token_domain + 31) / 32);
                std::vector<std::uint32_t> host_base_bits(bitset_words, 0U);
                for (const std::int32_t id : unique_base) {
                    host_base_bits[static_cast<std::size_t>(id) >> 5] |=
                        (1U << (static_cast<std::uint32_t>(id) & 31U));
                }
                CUDA_CHECK(cudaMalloc(&built->d_base_bits, bitset_words * sizeof(std::uint32_t)));
                CUDA_CHECK(cudaMemcpy(built->d_base_bits, host_base_bits.data(),
                                      bitset_words * sizeof(std::uint32_t),
                                      cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMalloc(&built->d_ring_cursor, sizeof(std::uint32_t)));
                CUDA_CHECK(cudaMemset(built->d_ring_cursor, 0, sizeof(std::uint32_t)));
                CUDA_CHECK(cudaMalloc(&built->d_prompt_stage,
                                      static_cast<std::size_t>(built->ring_rows) *
                                          sizeof(std::int32_t)));
                for (int i = 0; i < 2; ++i) {
                    void* stage_raw = nullptr;
                    CUDA_CHECK(cudaHostAlloc(&stage_raw,
                                             static_cast<std::size_t>(built->ring_rows) *
                                                 sizeof(std::int32_t),
                                             cudaHostAllocDefault));
                    built->h_stage[i] = static_cast<std::int32_t*>(stage_raw);
                    CUDA_CHECK(
                        cudaEventCreateWithFlags(&built->stage_done[i], cudaEventDisableTiming));
                }
                built->ctx.reset(token_domain, unique_base.data(), n_base, built->ring_rows,
                                 built->prompt_rows);
            }
            attach_shortlist_q4(*built, output_head);
            if (nvfp4_head && built->ring_rows == 0 && nvfp4_dflash_shortlist_pack_enabled() &&
                built->n_base == built->n_rows && built->n_rows > 0 &&
                (built->n_rows % 128) == 0 && valid_fused_nvfp4_head_weight(output_head)) {
                const std::size_t code_bytes =
                    static_cast<std::size_t>(built->n_rows) *
                    static_cast<std::size_t>(output_head.k / 2);
                const std::size_t scale_bytes =
                    static_cast<std::size_t>(built->n_rows) *
                    static_cast<std::size_t>(output_head.k / 16);
                void* p_codes  = nullptr;
                void* p_scales = nullptr;
                if (cudaMalloc(&p_codes, code_bytes) == cudaSuccess) {
                    if (cudaMalloc(&p_scales, scale_bytes) == cudaSuccess) {
                        dflash_pack_nvfp4_shortlist_launch(
                            output_head, static_cast<const std::int32_t*>(built->row_ids_dev),
                            built->n_rows, p_codes, p_scales, nullptr);
                        CUDA_CHECK(cudaStreamSynchronize(nullptr));
                        built->packed_nvfp4_codes                    = p_codes;
                        built->packed_nvfp4_scales                   = p_scales;
                        built->packed_nvfp4_head                     = output_head;
                        built->packed_nvfp4_head.qdata               = p_codes;
                        built->packed_nvfp4_head.scales              = p_scales;
                        built->packed_nvfp4_head.n                   = built->n_rows;
                        built->packed_nvfp4_head.shape[0]            = built->n_rows;
                        built->packed_nvfp4_head.padded_shape[0]     = built->n_rows;
                        built->packed_nvfp4_ready                    = true;
                    } else {
                        (void)cudaGetLastError();
                        (void)cudaFree(p_codes);
                    }
                } else {
                    (void)cudaGetLastError();
                }
            }
            }
        } else {
            built->n_rows = token_domain;
        }
        reg.entries.push_back(std::move(built));
        entry = reg.entries.back().get();
    }

    const std::int32_t want_k    = std::max(entry->max_k, norm_k);
    const std::int32_t want_cols = std::max(entry->max_columns, cols_cap);
    const std::size_t nvfp4_scratch_cols = static_cast<std::size_t>(
        want_k <= 16 ? std::min(std::max(want_cols, 32), 32) : std::min(want_cols, 16));
    const std::size_t need_bytes =
        is_nvfp4_head_qtype(output_head.qtype)
            ? ((want_k <= 16 ? std::size_t{1056} : std::size_t{272}) * nvfp4_scratch_cols *
               static_cast<std::size_t>(want_k) * sizeof(std::uint64_t))
            : dflash_fused_head_top_k_scratch_bytes(entry->n_rows, want_cols, want_k);
    if (need_bytes > 0 &&
        (entry->scratch_dev == nullptr || entry->scratch_tensor.bytes() < need_bytes)) {
        void* new_scratch = nullptr;
        if (cudaMalloc(&new_scratch, need_bytes) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        // Earlier captured CUDA graphs may still reference the old scratch pointer; keep it alive until shutdown.
        if (entry->scratch_dev != nullptr) { entry->retired_scratch.push_back(entry->scratch_dev); }
        entry->scratch_dev    = new_scratch;
        entry->scratch_tensor = Tensor(new_scratch, DType::U8, {static_cast<std::int32_t>(need_bytes)});
    }
    entry->max_k       = want_k;
    entry->max_columns = want_cols;
    if (entry->scratch_dev != nullptr) {
        tls_prep = {cur_epoch, dev_id, output_head.qdata, base_key, want_k, want_cols};
    }
    return entry->scratch_dev != nullptr;
}

void dflash_shortlist_note_tokens(const Weight& output_head, const std::int32_t* ids,
                                  std::size_t count, bool is_prompt) noexcept {
    if (output_head.qdata == nullptr || ids == nullptr || count == 0) { return; }
    int dev_id = 0;
    if (cudaGetDevice(&dev_id) != cudaSuccess) { return; }
    auto& reg = shortlist_registry();
    std::lock_guard<std::mutex> lock(reg.mu);
    for (const auto& entry : reg.entries) {
        if (!entry || entry->device_id != dev_id ||
            entry->output_head_key != output_head.qdata || entry->row_ids_dev == nullptr ||
            entry->ring_rows <= 0 || entry->d_ring_cursor == nullptr) {
            continue;
        }
        const std::lock_guard<std::mutex> ctx_lock(entry->ctx_mu);
        auto& scored         = entry->ctx.scored;
        const std::size_t nv = scored.size();
        if (nv == 0) { continue; }
        if (is_prompt) {
            std::size_t from      = 0;
            std::int64_t distinct = 0;
            for (std::size_t rev = count; rev > 0; --rev) {
                const std::size_t i  = rev - 1;
                const std::int32_t t = ids[i];
                if (t < 0 || static_cast<std::size_t>(t) >= nv ||
                    scored[static_cast<std::size_t>(t)] != 0U) {
                    continue;
                }
                if (distinct == entry->prompt_rows) {
                    from = i + 1;
                    break;
                }
                scored[static_cast<std::size_t>(t)] = 3U;
                ++distinct;
            }
            for (std::size_t i = from; i < count; ++i) {
                const std::int32_t t = ids[i];
                if (t < 0 || static_cast<std::size_t>(t) >= nv ||
                    scored[static_cast<std::size_t>(t)] != 3U) {
                    continue;
                }
                scored[static_cast<std::size_t>(t)] = 0U;
                entry->pending_tokens.push_back(t);
            }
        } else {
            for (std::size_t i = 0; i < count; ++i) {
                const std::int32_t t = ids[i];
                if (t >= 0 && static_cast<std::size_t>(t) < nv &&
                    scored[static_cast<std::size_t>(t)] == 0U) {
                    entry->pending_tokens.push_back(t);
                }
            }
        }
        const std::size_t cap = static_cast<std::size_t>(entry->ring_rows);
        if (entry->pending_tokens.size() > cap) {
            entry->pending_tokens.erase(
                entry->pending_tokens.begin(),
                entry->pending_tokens.end() - static_cast<std::ptrdiff_t>(cap));
        }
        if (!entry->pending_tokens.empty() &&
            !entry->has_pending_uploads.exchange(true, std::memory_order_acq_rel)) {
            g_shortlist_pending_uploads.fetch_add(1, std::memory_order_release);
        }
    }
}

void dflash_shortlist_sync_and_upload(const Weight& output_head, const std::int32_t* anchors,
                                      std::int32_t anchor_count, cudaStream_t stream) {
    if (output_head.qdata == nullptr) { return; }
    if ((anchors == nullptr || anchor_count <= 0) &&
        g_shortlist_pending_uploads.load(std::memory_order_acquire) == 0) {
        return;
    }
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) {
        return;
    }
    int dev_id = 0;
    if (cudaGetDevice(&dev_id) != cudaSuccess) { return; }
    std::vector<ShortlistEntry*> targets;
    {
        auto& reg = shortlist_registry();
        std::lock_guard<std::mutex> lock(reg.mu);
        for (const auto& entry : reg.entries) {
            if (entry && entry->device_id == dev_id &&
                entry->output_head_key == output_head.qdata && entry->row_ids_dev != nullptr &&
                entry->ring_rows > 0 && entry->d_ring_cursor != nullptr) {
                targets.push_back(entry.get());
            }
        }
    }
    if (targets.empty()) { return; }

    for (ShortlistEntry* target : targets) {
        const std::lock_guard<std::mutex> ctx_lock(target->ctx_mu);
        const std::size_t nv = target->ctx.scored.size();
        if (anchors != nullptr && anchor_count > 0 && nv > 0) {
            for (std::int32_t i = 0; i < anchor_count; ++i) {
                const std::int32_t t = anchors[i];
                if (t >= 0 && static_cast<std::size_t>(t) < nv &&
                    target->ctx.scored[static_cast<std::size_t>(t)] == 0U) {
                    target->pending_tokens.push_back(t);
                }
            }
            const std::size_t cap = static_cast<std::size_t>(target->ring_rows);
            if (target->pending_tokens.size() > cap) {
                target->pending_tokens.erase(
                    target->pending_tokens.begin(),
                    target->pending_tokens.end() - static_cast<std::ptrdiff_t>(cap));
            }
        }
        if (target->pending_tokens.empty()) {
            if (target->has_pending_uploads.exchange(false, std::memory_order_acq_rel)) {
                g_shortlist_pending_uploads.fetch_sub(1, std::memory_order_release);
            }
            continue;
        }

        const int slot  = target->stage_slot & 1;
        const int other = slot ^ 1;
        if (target->stage_pending[slot] && target->stage_done[slot] != nullptr) {
            const cudaError_t q = cudaEventQuery(target->stage_done[slot]);
            if (q == cudaErrorNotReady) {
                CUDA_CHECK(cudaEventSynchronize(target->stage_done[slot]));
            } else {
                CUDA_CHECK(q);
            }
            target->stage_pending[slot] = false;
        }

        const std::size_t up_count = std::min<std::size_t>(
            target->pending_tokens.size(), static_cast<std::size_t>(target->ring_rows));
        std::copy_n(target->pending_tokens.end() - static_cast<std::ptrdiff_t>(up_count), up_count,
                    target->h_stage[slot]);
        target->pending_tokens.clear();
        if (target->has_pending_uploads.exchange(false, std::memory_order_acq_rel)) {
            g_shortlist_pending_uploads.fetch_sub(1, std::memory_order_release);
        }

        if (target->stage_pending[other] && target->stage_done[other] != nullptr) {
            const cudaError_t q = cudaEventQuery(target->stage_done[other]);
            if (q == cudaSuccess) {
                target->stage_pending[other] = false;
            } else if (q == cudaErrorNotReady) {
                if (target->last_stream != stream) {
                    CUDA_CHECK(cudaStreamWaitEvent(stream, target->stage_done[other], 0));
                }
            } else {
                CUDA_CHECK(q);
            }
        }

        CUDA_CHECK(cudaMemcpyAsync(target->d_prompt_stage, target->h_stage[slot],
                                   up_count * sizeof(std::int32_t), cudaMemcpyHostToDevice,
                                   stream));
        dflash_shortlist_append_launch(
            static_cast<const std::int32_t*>(target->d_prompt_stage), nullptr, 0,
            static_cast<std::int32_t>(up_count), false,
            static_cast<const std::uint32_t*>(target->d_base_bits), target->token_domain,
            static_cast<std::int32_t*>(target->row_ids_dev) + target->n_base,
            target->ring_rows,
            static_cast<std::uint32_t*>(target->d_ring_cursor), stream);
        CUDA_CHECK(cudaEventRecord(target->stage_done[slot], stream));
        target->stage_pending[slot] = true;
        target->last_stream         = stream;
        target->stage_slot          = other;
    }
}

void dflash_shortlist_release(const Weight& output_head) noexcept {
    if (output_head.qdata == nullptr) { return; }
    int dev_id = 0;
    if (cudaGetDevice(&dev_id) != cudaSuccess) {
        (void)cudaGetLastError();
        return;
    }
    auto& reg = shortlist_registry();
    std::vector<std::unique_ptr<ShortlistEntry>> doomed;
    {
        std::lock_guard<std::mutex> lock(reg.mu);
        auto it = reg.entries.begin();
        while (it != reg.entries.end()) {
            if (*it && (*it)->device_id == dev_id &&
                (*it)->output_head_key == output_head.qdata) {
                doomed.push_back(std::move(*it));
                it = reg.entries.erase(it);
            } else {
                ++it;
            }
        }
        g_shortlist_epoch.fetch_add(1, std::memory_order_release);
    }
    {
        const std::lock_guard<std::mutex> lock(static_base_reg_mutex());
        auto& sbr = static_base_reg();
        sbr.erase(std::remove_if(sbr.begin(), sbr.end(),
                                 [&](const RegisteredStaticBase& r) {
                                     return r.device_id == dev_id &&
                                            r.output_key == output_head.qdata;
                                 }),
                  sbr.end());
    }
    {
        const std::lock_guard<std::mutex> lock(q4_head_reg_mutex());
        auto& q4r = q4_head_reg();
        q4r.erase(std::remove_if(q4r.begin(), q4r.end(),
                                 [&](const RegisteredQ4Head& r) {
                                     return r.device_id == dev_id &&
                                            r.output_key == output_head.qdata;
                                 }),
                  q4r.end());
    }
    for (const auto& entry : doomed) {
        if (!entry) { continue; }
        if (entry->has_pending_uploads.exchange(false, std::memory_order_acq_rel)) {
            g_shortlist_pending_uploads.fetch_sub(1, std::memory_order_release);
        }
        free_shortlist_entry(*entry);
    }
}

void dflash_shortlist_record_decode(const Weight& output_head, const Tensor* base_token_ids,
                                    const Tensor& tokens, const Tensor* counts,
                                    cudaStream_t stream) {
    if (output_head.qdata == nullptr || tokens.data == nullptr) { return; }
    int dev_id = 0;
    if (cudaGetDevice(&dev_id) != cudaSuccess) { return; }
    if (!use_shortlist_for_head(output_head, base_token_ids)) { return; }
    const void* base_key   = base_token_ids != nullptr ? base_token_ids->data : nullptr;
    ShortlistEntry* target = nullptr;
    {
        auto& reg = shortlist_registry();
        std::lock_guard<std::mutex> lock(reg.mu);
        for (const auto& entry : reg.entries) {
            if (entry && entry->device_id == dev_id &&
                entry->output_head_key == output_head.qdata && entry->base_ids_key == base_key &&
                entry->row_ids_dev != nullptr && entry->ring_rows > 0 &&
                entry->d_base_bits != nullptr && entry->d_ring_cursor != nullptr) {
                target = entry.get();
                break;
            }
        }
    }
    if (target == nullptr) { return; }
    if (counts != nullptr && counts->data != nullptr) {
        const std::int32_t batch = tokens.ne[1];
        const std::int32_t stride = std::max<std::int32_t>(
            tokens.ne[0], static_cast<std::int32_t>(tokens.nb[1] / sizeof(std::int32_t)));
        dflash_shortlist_append_launch(
            static_cast<const std::int32_t*>(tokens.data),
            static_cast<const std::int32_t*>(counts->data), stride, batch, true,
            static_cast<const std::uint32_t*>(target->d_base_bits), target->token_domain,
            static_cast<std::int32_t*>(target->row_ids_dev) + target->n_base,
            target->ring_rows,
            static_cast<std::uint32_t*>(target->d_ring_cursor), stream);
    } else {
        dflash_shortlist_append_launch(
            static_cast<const std::int32_t*>(tokens.data), nullptr, 0, tokens.ne[0], false,
            static_cast<const std::uint32_t*>(target->d_base_bits), target->token_domain,
            static_cast<std::int32_t*>(target->row_ids_dev) + target->n_base,
            target->ring_rows,
            static_cast<std::uint32_t*>(target->d_ring_cursor), stream);
    }
}

bool dflash_shortlist_views(const Weight& output_head, const Tensor* base_token_ids,
                            const Tensor*& out_row_ids, const Tensor*& out_scratch,
                            std::int32_t& out_domain) noexcept {
    out_row_ids = nullptr;
    out_scratch = nullptr;
    out_domain  = 0;
    if (output_head.qdata == nullptr) { return false; }
    const bool use_shortlist = use_shortlist_for_head(output_head, base_token_ids);
    int dev_id = 0;
    if (cudaGetDevice(&dev_id) != cudaSuccess) { return false; }
    const void* base_key = (base_token_ids != nullptr && use_shortlist) ? base_token_ids->data
                                                                        : nullptr;
    auto& reg            = shortlist_registry();
    std::lock_guard<std::mutex> lock(reg.mu);
    for (const auto& entry : reg.entries) {
        if (entry && entry->device_id == dev_id &&
            entry->output_head_key == output_head.qdata && entry->base_ids_key == base_key &&
            entry->scratch_dev != nullptr) {
            out_row_ids = entry->row_ids_dev != nullptr ? &entry->row_ids_tensor : nullptr;
            out_scratch = &entry->scratch_tensor;
            out_domain  = entry->n_rows;
            return true;
        }
    }
    return false;
}

void dflash_validate_walk_inputs(const Tensor& anchors, const Tensor& ids, const Tensor& values,
                                 const Tensor& hidden, const Tensor& predecessor,
                                 const Tensor& successor, std::int32_t positions,
                                 const Tensor& drafts, const Tensor* frontiers,
                                 const SamplingConfig* sampling, const Tensor* draft_dist_ids,
                                 const Tensor* draft_dist_probs,
                                 const Tensor* draft_chosen_prob) {
    constexpr const char* op = "dflash_select_walk";
    const std::int32_t k       = ids.ne[0];
    const std::int32_t columns = ids.ne[1];
    const std::int32_t lanes   = columns / positions;
    const std::int32_t dims    = hidden.ne[0];
    require(k >= 1 && k <= 32, op, "K must be 1..32");
    require(positions >= 1 && columns > 0 && columns % positions == 0, op,
            "columns must be whole lanes of `positions` drafts");
    require(matrix(ids, DType::I32, k, columns) && matrix(values, DType::FP32, k, columns), op,
            "ids and values must be contiguous [K, columns] I32 and F32 matrices");
    require(dims >= 32 && dims <= 1024 && dims % 32 == 0 && matrix(hidden, DType::BF16, dims, columns),
            op, "hidden must be a contiguous BF16 [D, columns] matrix, D a multiple of 32 up to 1024");
    require(predecessor.ne[1] > 0 && matrix(predecessor, DType::BF16, dims, predecessor.ne[1]) &&
                matrix(successor, DType::BF16, dims, predecessor.ne[1]), op,
            "the codebooks must be contiguous BF16 [D, V] matrices");
    require(anchors.data != nullptr && anchors.dtype == DType::I32 &&
                anchors.ne[0] == lanes && anchors.ne[1] == 1 && anchors.is_contiguous(),
            op, "anchors must be a contiguous I32 [B] vector");
    require(drafts.data != nullptr && drafts.dtype == DType::I32 && drafts.ne[0] == columns &&
                drafts.ne[1] == 1 && drafts.is_contiguous(), op,
            "drafts must be a contiguous I32 [P*B] vector");
    if (sampling != nullptr) {
        require(frontiers != nullptr && frontiers->data != nullptr && frontiers->dtype == DType::I32 &&
                    frontiers->ne[0] == lanes && frontiers->ne[1] == 1 && frontiers->is_contiguous(),
                op, "frontiers must be a contiguous I32 [B] vector when sampling is set");
    }
    const bool has_any_dist =
        draft_dist_ids != nullptr || draft_dist_probs != nullptr || draft_chosen_prob != nullptr;
    if (has_any_dist) {
        require(draft_dist_ids != nullptr && draft_dist_probs != nullptr && draft_chosen_prob != nullptr,
                op, "draft_dist_ids, draft_dist_probs, and draft_chosen_prob must all be non-null");
        const auto match_dist = [k, positions, lanes, columns](const Tensor& t, DType dt) {
            if (t.data == nullptr || t.dtype != dt || !t.is_contiguous() || t.ne[3] != 1) { return false; }
            return (t.ne[0] == k && t.ne[1] == columns && t.ne[2] == 1) ||
                   (t.ne[0] == k && t.ne[1] == positions && t.ne[2] == lanes);
        };
        require(match_dist(*draft_dist_ids, DType::I32) && match_dist(*draft_dist_probs, DType::FP32),
                op, "draft_dist_ids/probs must be contiguous [K, P, B] or [K, P*B]");
        require(draft_chosen_prob->data != nullptr && draft_chosen_prob->dtype == DType::FP32 &&
                    draft_chosen_prob->is_contiguous() && draft_chosen_prob->ne[2] == 1 &&
                    draft_chosen_prob->ne[3] == 1 &&
                    ((draft_chosen_prob->ne[0] == columns && draft_chosen_prob->ne[1] == 1) ||
                     (draft_chosen_prob->ne[0] == positions && draft_chosen_prob->ne[1] == lanes)),
                op, "draft_chosen_prob must be contiguous FP32 [P, B] or [P*B]");
    }
}

void dflash_select_walk_tree(const Tensor& anchors, const Tensor& ids, const Tensor& values,
                             const Tensor& hidden, const Tensor& predecessor,
                             const Tensor& successor, std::int32_t positions, Tensor& drafts,
                             cudaStream_t stream, const Tensor* frontiers,
                             const SamplingConfig* sampling, Tensor* draft_dist_ids,
                             Tensor* draft_dist_probs, Tensor* draft_chosen_prob,
                             float draw_temp_scale, Tensor* draft_conf,
                             const DFlashTreeLaunchArgs& tree) {
    dflash_validate_walk_inputs(anchors, ids, values, hidden, predecessor, successor, positions,
                                drafts, frontiers, sampling, draft_dist_ids, draft_dist_probs,
                                draft_chosen_prob);
    dflash_select_walk_launch(anchors, ids, values, hidden, predecessor, successor, positions,
                              drafts, stream, frontiers, sampling, draft_dist_ids,
                              draft_dist_probs, draft_chosen_prob, draw_temp_scale, draft_conf,
                              &tree);
}

} // namespace detail

void dflash_select_walk(const Tensor& anchors, const Tensor& ids, const Tensor& values,
                        const Tensor& hidden, const Tensor& predecessor, const Tensor& successor,
                        std::int32_t positions, Tensor& drafts, cudaStream_t stream,
                        const Tensor* frontiers, const SamplingConfig* sampling,
                        Tensor* draft_dist_ids, Tensor* draft_dist_probs,
                        Tensor* draft_chosen_prob) {
    detail::dflash_validate_walk_inputs(anchors, ids, values, hidden, predecessor, successor,
                                        positions, drafts, frontiers, sampling, draft_dist_ids,
                                        draft_dist_probs, draft_chosen_prob);
    detail::dflash_select_walk_launch(anchors, ids, values, hidden, predecessor, successor,
                                      positions, drafts, stream, frontiers, sampling,
                                      draft_dist_ids, draft_dist_probs, draft_chosen_prob);
}

void dflash_hc_mean_streams(const Tensor& residual, std::int32_t streams, Tensor& hidden,
                            cudaStream_t stream) {
    constexpr const char* op = "dflash_hc_mean_streams";
    const std::int32_t hidden_width = hidden.ne[0];
    const std::int32_t columns      = hidden.ne[1];
    require(streams >= 1 && hidden_width > 0 && (hidden_width % 8) == 0 && columns > 0,
            op, "hidden must be [H, tokens] with H divisible by 8");
    require(matrix(residual, DType::BF16, streams * hidden_width, columns), op,
            "residual must be contiguous BF16 [streams*H, tokens]");
    require(matrix(hidden, DType::BF16, hidden_width, columns), op,
            "hidden must be contiguous BF16 [H, tokens]");
    require(aligned16(residual.data) && aligned16(hidden.data), op,
            "residual and hidden must be 16-byte aligned");
    detail::dflash_hc_mean_streams_launch(residual, streams, hidden, stream);
}

} // namespace sinfer::ops
