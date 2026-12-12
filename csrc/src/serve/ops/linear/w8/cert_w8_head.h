#pragma once
// Certified two-stage exact W8G32_F16S LM head for decode / speculative verify (T <= 8):
// streams a 4-bit q4_tile proxy (~272 MiB for 248320 x 2048), establishes exact Cauchy-Schwarz
// upper/lower bounds U_{r,t} / L_{r,t} = p_r . x_t +/- ||x_t||_2 * B_r, and rescores ONLY blocks
// whose upper bound reaches column t's certified threshold using exact W8G32_F16S MMA.
//
// Lossless for greedy (T=0, exact winner + logit) and top_k <= 64 (exact top_k logits when no
// logit_bias / bitmask / suppression / frequency-or-presence-or-repetition penalties are active).
// Adapted from invergent-ai/surogate's HeadCertificate design (Apache-2.0).

#include "api/ops/sampling.h"
#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace sinfer::ops {

inline constexpr std::int32_t kCertW8MaxTokens = 256;
inline constexpr std::int32_t kCertW8MaxTopK   = 32;

struct CertW8Certificate {
    const SamplingConfig* configs = nullptr;
    std::int32_t domain           = 0;
    std::int32_t lanes            = 0;
    std::int32_t width            = 0;
    bool greedy_only              = false;
};

[[nodiscard]] const CertW8Certificate* cert_w8_active() noexcept;

struct ScopedCertW8Head {
    ScopedCertW8Head(const SamplingConfig* configs, std::int32_t domain, std::int32_t lanes,
                     std::int32_t width, bool greedy_only = false) noexcept;
    ~ScopedCertW8Head();
    ScopedCertW8Head(const ScopedCertW8Head&)            = delete;
    ScopedCertW8Head& operator=(const ScopedCertW8Head&) = delete;

private:
    CertW8Certificate current_;
    const CertW8Certificate* previous_;
};

[[nodiscard]] bool cert_w8_head_enabled() noexcept;
bool cert_w8_head_prepare(const Weight& w, cudaStream_t stream);
[[nodiscard]] std::size_t cert_w8_head_bytes() noexcept;

namespace detail {
bool cert_w8_head_launch(const Tensor& x, const Weight& w, Tensor& logits, cudaStream_t stream);
} // namespace detail

} // namespace sinfer::ops
