#pragma once
// SIMD utilities for poker solver
// Provides cross-platform SIMD support for x86 (AVX2/SSE) and ARM (NEON)

#include <cstdint>
#include <cstddef>
#include <algorithm>
#include <cmath>

// Platform detection and SIMD includes
#if defined(__AVX2__)
    #include <immintrin.h>
    #define SIMD_AVX2 1
#elif defined(__SSE4_1__)
    #include <smmintrin.h>
    #define SIMD_SSE4 1
#elif defined(__ARM_NEON) || defined(__ARM_NEON__)
    #include <arm_neon.h>
    #define SIMD_NEON 1
#endif

namespace simd {

// Maximum actions we need to handle (9 in poker, pad to 16 for alignment)
static constexpr int MAX_ACTIONS = 16;
static constexpr int ALIGNMENT = 32;

// Aligned storage for SIMD operations
struct alignas(ALIGNMENT) AlignedFloats {
    float data[MAX_ACTIONS] = {0};
    
    float& operator[](size_t i) { return data[i]; }
    const float& operator[](size_t i) const { return data[i]; }
    float* ptr() { return data; }
    const float* ptr() const { return data; }
};

// ============================================================================
// Scalar fallback implementation (always available)
// ============================================================================

inline float sum_positive_scalar(const float* values, int n) {
    float sum = 0.0f;
    for (int i = 0; i < n; i++) {
        sum += std::max(0.0f, values[i]);
    }
    return sum;
}

inline void normalize_positive_scalar(const float* input, float* output, int n, float sum) {
    if (sum > 0.0f) {
        float inv_sum = 1.0f / sum;
        for (int i = 0; i < n; i++) {
            output[i] = std::max(0.0f, input[i]) * inv_sum;
        }
    } else {
        float uniform = 1.0f / n;
        for (int i = 0; i < n; i++) {
            output[i] = uniform;
        }
    }
}

// ============================================================================
// AVX2 implementation (x86-64 with AVX2 support)
// ============================================================================

#ifdef SIMD_AVX2

inline float horizontal_sum_avx(__m256 v) {
    // Sum all 8 floats in the vector
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 sum = _mm_add_ps(lo, hi);
    sum = _mm_hadd_ps(sum, sum);
    sum = _mm_hadd_ps(sum, sum);
    return _mm_cvtss_f32(sum);
}

inline float sum_positive_avx2(const float* values, int n) {
    __m256 sum = _mm256_setzero_ps();
    __m256 zero = _mm256_setzero_ps();
    
    // Process 8 floats at a time
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_loadu_ps(&values[i]);
        __m256 pos_v = _mm256_max_ps(v, zero);
        sum = _mm256_add_ps(sum, pos_v);
    }
    
    float result = horizontal_sum_avx(sum);
    
    // Handle remaining elements
    for (; i < n; i++) {
        result += std::max(0.0f, values[i]);
    }
    
    return result;
}

inline void normalize_positive_avx2(const float* input, float* output, int n, float sum) {
    if (sum <= 0.0f) {
        float uniform = 1.0f / n;
        for (int i = 0; i < n; i++) {
            output[i] = uniform;
        }
        return;
    }
    
    __m256 inv_sum = _mm256_set1_ps(1.0f / sum);
    __m256 zero = _mm256_setzero_ps();
    
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_loadu_ps(&input[i]);
        __m256 pos_v = _mm256_max_ps(v, zero);
        __m256 result = _mm256_mul_ps(pos_v, inv_sum);
        _mm256_storeu_ps(&output[i], result);
    }
    
    // Handle remaining elements
    float inv_sum_scalar = 1.0f / sum;
    for (; i < n; i++) {
        output[i] = std::max(0.0f, input[i]) * inv_sum_scalar;
    }
}

#endif // SIMD_AVX2

// ============================================================================
// NEON implementation (ARM64, including Apple Silicon)
// ============================================================================

#ifdef SIMD_NEON

inline float horizontal_sum_neon(float32x4_t v) {
    float32x2_t sum = vadd_f32(vget_low_f32(v), vget_high_f32(v));
    sum = vpadd_f32(sum, sum);
    return vget_lane_f32(sum, 0);
}

inline float sum_positive_neon(const float* values, int n) {
    float32x4_t sum = vdupq_n_f32(0.0f);
    float32x4_t zero = vdupq_n_f32(0.0f);
    
    // Process 4 floats at a time
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        float32x4_t v = vld1q_f32(&values[i]);
        float32x4_t pos_v = vmaxq_f32(v, zero);
        sum = vaddq_f32(sum, pos_v);
    }
    
    float result = horizontal_sum_neon(sum);
    
    // Handle remaining elements
    for (; i < n; i++) {
        result += std::max(0.0f, values[i]);
    }
    
    return result;
}

inline void normalize_positive_neon(const float* input, float* output, int n, float sum) {
    if (sum <= 0.0f) {
        float uniform = 1.0f / n;
        for (int i = 0; i < n; i++) {
            output[i] = uniform;
        }
        return;
    }
    
    float32x4_t inv_sum = vdupq_n_f32(1.0f / sum);
    float32x4_t zero = vdupq_n_f32(0.0f);
    
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        float32x4_t v = vld1q_f32(&input[i]);
        float32x4_t pos_v = vmaxq_f32(v, zero);
        float32x4_t result = vmulq_f32(pos_v, inv_sum);
        vst1q_f32(&output[i], result);
    }
    
    // Handle remaining elements
    float inv_sum_scalar = 1.0f / sum;
    for (; i < n; i++) {
        output[i] = std::max(0.0f, input[i]) * inv_sum_scalar;
    }
}

#endif // SIMD_NEON

// ============================================================================
// Unified interface - automatically selects best implementation
// ============================================================================

inline float sum_positive(const float* values, int n) {
#ifdef SIMD_AVX2
    return sum_positive_avx2(values, n);
#elif defined(SIMD_NEON)
    return sum_positive_neon(values, n);
#else
    return sum_positive_scalar(values, n);
#endif
}

inline void normalize_positive(const float* input, float* output, int n, float sum) {
#ifdef SIMD_AVX2
    normalize_positive_avx2(input, output, n, sum);
#elif defined(SIMD_NEON)
    normalize_positive_neon(input, output, n, sum);
#else
    normalize_positive_scalar(input, output, n, sum);
#endif
}

// Batch weighted add: output[i] += values[i] * weight
inline void vadd_weighted(float* output, const float* values, float weight, int n) {
#ifdef SIMD_NEON
    float32x4_t w = vdupq_n_f32(weight);
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        float32x4_t v = vld1q_f32(&values[i]);
        float32x4_t o = vld1q_f32(&output[i]);
        vst1q_f32(&output[i], vmlaq_f32(o, v, w));
    }
    for (; i < n; i++) output[i] += values[i] * weight;
#elif defined(SIMD_AVX2)
    __m256 w = _mm256_set1_ps(weight);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_loadu_ps(&values[i]);
        __m256 o = _mm256_loadu_ps(&output[i]);
        _mm256_storeu_ps(&output[i], _mm256_fmadd_ps(v, w, o));
    }
    for (; i < n; i++) output[i] += values[i] * weight;
#else
    for (int i = 0; i < n; i++) output[i] += values[i] * weight;
#endif
}

// Batch non-negative clamp: output[i] = max(0.0f, output[i])
inline void vmax_zero(float* output, int n) {
#ifdef SIMD_NEON
    float32x4_t zero = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        vst1q_f32(&output[i], vmaxq_f32(vld1q_f32(&output[i]), zero));
    }
    for (; i < n; i++) output[i] = std::max(0.0f, output[i]);
#elif defined(SIMD_AVX2)
    __m256 zero = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(&output[i], _mm256_max_ps(_mm256_loadu_ps(&output[i]), zero));
    }
    for (; i < n; i++) output[i] = std::max(0.0f, output[i]);
#else
    for (int i = 0; i < n; i++) output[i] = std::max(0.0f, output[i]);
#endif
}

// Batch add: output[i] += values[i]
inline void vadd(float* output, const float* values, int n) {
#ifdef SIMD_NEON
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        vst1q_f32(&output[i], vaddq_f32(vld1q_f32(&output[i]), vld1q_f32(&values[i])));
    }
    for (; i < n; i++) output[i] += values[i];
#elif defined(SIMD_AVX2)
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(&output[i], _mm256_add_ps(_mm256_loadu_ps(&output[i]), _mm256_loadu_ps(&values[i])));
    }
    for (; i < n; i++) output[i] += values[i];
#else
    for (int i = 0; i < n; i++) output[i] += values[i];
#endif
}

// Complete regret matching in one call
inline void regret_match(const float* regrets, float* strategy, int n) {
    float sum = sum_positive(regrets, n);
    normalize_positive(regrets, strategy, n, sum);
}

// Batch decompression from int16_t to float (useful for CompactInfoSet)
inline void decompress_batch(const int16_t* compressed, float* output, int n, float scale) {
#ifdef SIMD_NEON
    int i = 0;
    float32x4_t scale_v = vdupq_n_f32(scale);
    for (; i + 4 <= n; i += 4) {
        int16x4_t i16 = vld1_s16(&compressed[i]);
        int32x4_t i32 = vmovl_s16(i16);
        float32x4_t f32 = vcvtq_f32_s32(i32);
        vst1q_f32(&output[i], vmulq_f32(f32, scale_v));
    }
    for (; i < n; i++) output[i] = static_cast<float>(compressed[i]) * scale;
#elif defined(SIMD_AVX2)
    int i = 0;
    __m256 scale_v = _mm256_set1_ps(scale);
    for (; i + 8 <= n; i += 8) {
        __m128i i16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(&compressed[i]));
        __m256i i32 = _mm256_cvtepi16_epi32(i16);
        __m256 f32 = _mm256_cvtepi32_ps(i32);
        _mm256_storeu_ps(&output[i], _mm256_mul_ps(f32, scale_v));
    }
    for (; i < n; i++) output[i] = static_cast<float>(compressed[i]) * scale;
#else
    for (int i = 0; i < n; i++) output[i] = static_cast<float>(compressed[i]) * scale;
#endif
}

// Batch compression from float to int16_t
inline void compress_batch(const float* input, int16_t* output, int n, float scale) {
    float inv_scale = 1.0f / (scale + 1e-6f);
#ifdef SIMD_NEON
    float32x4_t inv_scale_v = vdupq_n_f32(inv_scale);
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        float32x4_t f32 = vld1q_f32(&input[i]);
        int32x4_t i32 = vcvtq_s32_f32(vmulq_f32(f32, inv_scale_v));
        // Clamp and narrow
        int16x4_t i16 = vqmovn_s32(i32);
        vst1_s16(&output[i], i16);
    }
    for (; i < n; i++) {
        float scaled = input[i] * inv_scale;
        output[i] = static_cast<int16_t>(std::max(-32768.0f, std::min(32767.0f, scaled)));
    }
#elif defined(SIMD_AVX2)
    __m256 inv_scale_v = _mm256_set1_ps(inv_scale);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 f32 = _mm256_loadu_ps(&input[i]);
        __m256i i32 = _mm256_cvtps_epi32(_mm256_mul_ps(f32, inv_scale_v));
        // Pack into int16
        __m128i lo = _mm256_castsi256_si128(i32);
        __m128i hi = _mm256_extracti128_si256(i32, 1);
        __m128i i16 = _mm_packs_epi32(lo, hi);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(&output[i]), i16);
    }
    for (; i < n; i++) {
        float scaled = input[i] * inv_scale;
        output[i] = static_cast<int16_t>(std::max(-32768.0f, std::min(32767.0f, scaled)));
    }
#else
    for (int i = 0; i < n; i++) {
        float scaled = input[i] * inv_scale;
        output[i] = static_cast<int16_t>(std::max(-32768.0f, std::min(32767.0f, scaled)));
    }
#endif
}

// Find max absolute value in array using SIMD
inline float max_abs(const float* values, int n) {
    float max_v = 0.0f;
#ifdef SIMD_NEON
    float32x4_t max_vec = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        float32x4_t v = vabsq_f32(vld1q_f32(&values[i]));
        max_vec = vmaxq_f32(max_vec, v);
    }
    float temp[4];
    vst1q_f32(temp, max_vec);
    max_v = std::max({temp[0], temp[1], temp[2], temp[3]});
    for (; i < n; i++) max_v = std::max(max_v, std::abs(values[i]));
#elif defined(SIMD_AVX2)
    __m256 max_vec = _mm256_setzero_ps();
    __m256 sign_mask = _mm256_set1_ps(-0.0f); // Mask for abs
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(&values[i]));
        max_vec = _mm256_max_ps(max_vec, v);
    }
    alignas(32) float temp[8];
    _mm256_store_ps(temp, max_vec);
    for (int j = 0; j < 8; j++) max_v = std::max(max_v, temp[j]);
    for (; i < n; i++) max_v = std::max(max_v, std::abs(values[i]));
#else
    for (int i = 0; i < n; i++) max_v = std::max(max_v, std::abs(values[i]));
#endif
    return max_v;
}

} // namespace simd
