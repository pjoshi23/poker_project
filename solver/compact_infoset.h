#pragma once
#include <vector>
#include <cstdint>
#include <algorithm>
#include <cmath>
#include "simd_utils.h"

// Compressed InfoSet using int16_t instead of float
// Provides 4x memory reduction with minimal accuracy loss
struct CompactInfoSet {
    int16_t* regret;           // Compressed regret values
    int16_t* strategy_sum;     // Compressed strategy sum values
    uint16_t num_actions;      // Number of actions
    uint16_t visit_count;      // How many times visited (for pruning)
    float regret_scale;        // Scale factor for regret
    float strategy_scale;      // Scale factor for strategy
    
    // Constants for compression
    static constexpr float INT16_MAX_F = 32767.0f;
    static constexpr float INT16_MIN_F = -32768.0f;
    static constexpr float SCALE_EPSILON = 1e-6f;
    
    CompactInfoSet() : regret(nullptr), strategy_sum(nullptr), 
                       num_actions(0), visit_count(0),
                       regret_scale(1.0f), strategy_scale(1.0f) {}
    
    // Initialize with pool allocation
    void init(int n_actions, void* pool_mem) {
        num_actions = n_actions;
        visit_count = 0;
        
        // Use pool memory for both arrays
        regret = static_cast<int16_t*>(pool_mem);
        strategy_sum = regret + n_actions;
        
        // Zero initialize
        for (int i = 0; i < n_actions; i++) {
            regret[i] = 0;
            strategy_sum[i] = 0;
        }
        
        regret_scale = 1.0f;
        strategy_scale = 1.0f;
    }
    
    // Get memory size needed for this infoset
    static size_t memory_size(int n_actions) {
        return n_actions * 2 * sizeof(int16_t); // regret + strategy_sum
    }
    
    // Compress and store regret value
    void set_regret(int idx, float value) {
        if (idx >= num_actions) return;
        
        // Update scale if needed
        float abs_val = std::abs(value);
        if (abs_val > regret_scale * INT16_MAX_F * 0.9f) {
            rescale_regrets(abs_val);
        }
        
        regret[idx] = compress_value(value, regret_scale);
    }
    
    // Get decompressed regret value
    float get_regret(int idx) const {
        if (idx >= num_actions) return 0.0f;
        return decompress_value(regret[idx], regret_scale);
    }
    
    // Add to regret (handles scaling automatically)
    void add_regret(int idx, float delta) {
        if (idx >= num_actions) return;
        
        float current = get_regret(idx);
        float new_val = current + delta;
        
        // Regret matching: keep non-negative
        new_val = std::max(0.0f, new_val);
        
        set_regret(idx, new_val);
    }
    
    // Compress and store strategy sum
    void add_strategy_sum(int idx, float value) {
        if (idx >= num_actions) return;
        
        float current = get_strategy_sum(idx);
        float new_val = current + value;
        
        // Update scale if needed
        float abs_val = std::abs(new_val);
        if (abs_val > strategy_scale * INT16_MAX_F * 0.9f) {
            rescale_strategy_sums(abs_val);
        }
        
        strategy_sum[idx] = compress_value(new_val, strategy_scale);
    }
    
    // Get decompressed strategy sum
    float get_strategy_sum(int idx) const {
        if (idx >= num_actions) return 0.0f;
        return decompress_value(strategy_sum[idx], strategy_scale);
    }

    // Batch decompression for SIMD
    void decompress_regrets(float* out_floats) const {
        for (int i = 0; i < num_actions; i++) {
            out_floats[i] = static_cast<float>(regret[i]) * regret_scale;
        }
    }

    void decompress_strategy_sums(float* out_floats) const {
        simd::decompress_batch(strategy_sum, out_floats, num_actions, strategy_scale);
    }

    // SIMD Batch Update for regrets
    void add_regrets_batch(const float* deltas) {
        simd::AlignedFloats current;
        simd::decompress_batch(regret, current.ptr(), num_actions, regret_scale);
        
        // Add deltas and apply max(0)
        simd::vadd(current.ptr(), deltas, num_actions);
        simd::vmax_zero(current.ptr(), num_actions);
        
        // Check if rescaling is needed
        float max_val = simd::max_abs(current.ptr(), num_actions);
        if (max_val > regret_scale * INT16_MAX_F * 0.9f) {
            regret_scale = max_val / (INT16_MAX_F * 0.8f);
        }
        
        // Compress back
        simd::compress_batch(current.ptr(), regret, num_actions, regret_scale);
    }

    // SIMD Batch Update for strategy sums
    void add_strategy_sums_batch(const float* values, float weight) {
        simd::AlignedFloats current;
        simd::decompress_batch(strategy_sum, current.ptr(), num_actions, strategy_scale);
        
        simd::vadd_weighted(current.ptr(), values, weight, num_actions);
        
        float max_val = simd::max_abs(current.ptr(), num_actions);
        if (max_val > strategy_scale * INT16_MAX_F * 0.9f) {
            strategy_scale = max_val / (INT16_MAX_F * 0.8f);
        }
        
        simd::compress_batch(current.ptr(), strategy_sum, num_actions, strategy_scale);
    }
    
    // Increment visit counter (for pruning)
    void increment_visits() {
        if (visit_count < 65535) visit_count++;
    }
    
    // Check if this infoset should be kept (pruning)
    bool should_keep(int min_visits, float regret_threshold) const {
        // Always keep if visited enough times
        if (visit_count >= min_visits) return true;
        
        // Check if has significant regret
        for (int i = 0; i < num_actions; i++) {
            if (std::abs(get_regret(i)) > regret_threshold) return true;
        }
        
        return false;
    }
    
private:
    // Compress float to int16_t
    static int16_t compress_value(float value, float scale) {
        float scaled = value / (scale + SCALE_EPSILON);
        scaled = std::max(INT16_MIN_F, std::min(INT16_MAX_F, scaled));
        return static_cast<int16_t>(scaled);
    }
    
    // Decompress int16_t to float
    static float decompress_value(int16_t compressed, float scale) {
        return static_cast<float>(compressed) * scale;
    }
    
    // Rescale all regret values when max is exceeded
    void rescale_regrets(float new_max) {
        float new_scale = new_max / (INT16_MAX_F * 0.8f);
        float scale_ratio = regret_scale / new_scale;
        
        for (int i = 0; i < num_actions; i++) {
            float val = get_regret(i);
            regret[i] = compress_value(val, new_scale);
        }
        
        regret_scale = new_scale;
    }
    
    // Rescale all strategy sum values
    void rescale_strategy_sums(float new_max) {
        float new_scale = new_max / (INT16_MAX_F * 0.8f);
        float scale_ratio = strategy_scale / new_scale;
        
        for (int i = 0; i < num_actions; i++) {
            float val = get_strategy_sum(i);
            strategy_sum[i] = compress_value(val, new_scale);
        }
        
        strategy_scale = new_scale;
    }
};

// Extension to InfosetKey for storing in map
struct InfosetKey {
    uint64_t cards_board;
    uint64_t history;
    
    bool operator==(const InfosetKey& other) const {
        return cards_board == other.cards_board && history == other.history;
    }
};

struct InfosetKeyHash {
    size_t operator()(const InfosetKey& k) const {
        // wyhash-style mixing for better distribution and fewer collisions
        // Uses 128-bit multiply and fold for high-quality hashing
        uint64_t a = k.cards_board ^ 0x2d358dccaa6c78a5ULL;
        uint64_t b = k.history ^ 0x8bb84b93962eacc9ULL;
        
        // 128-bit multiply using __uint128_t (GCC/Clang)
        __uint128_t r = static_cast<__uint128_t>(a) * static_cast<__uint128_t>(b);
        
        // Fold the 128-bit result to 64-bit
        return static_cast<size_t>(r ^ (r >> 64));
    }
};