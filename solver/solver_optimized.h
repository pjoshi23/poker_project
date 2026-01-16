#pragma once
#include "state.h"
#include "ranges.h"
#include "compact_infoset.h"
#include "infoset_pool.h"
#include "simd_utils.h"
#include <unordered_map>
#include <vector>
#include <string>
#include <thread>

// Memory-optimized MCCFR Solver
class OptimizedMCCFRSolver {
public:
    // Pruning thresholds

    static constexpr bool USE_CFR_PLUS = true;           // Enable CFR+
    static constexpr bool USE_DISCOUNTING = true;        // Enable discounting
    static constexpr int DISCOUNT_INTERVAL = 10000;      // Discount every N iterations
    static constexpr float REGRET_DISCOUNT_ALPHA = 1.5f;
    static constexpr float STRATEGY_DISCOUNT_BETA = 0.5f;
    static constexpr int DISCOUNT_THRESHOLD = 50000;

    static constexpr int MIN_VISIT_COUNT = 10;
    static constexpr float REGRET_PRUNE_THRESHOLD = 0.01f;
    static constexpr int PRUNE_INTERVAL = 50000; // Prune every N iterations
    
    OptimizedMCCFRSolver() = default;
    
    // Solve with ranges
    void solve_situation(int hero_card1, int hero_card2, int hero_position,
                        const std::vector<int>& board, const std::string& history,
                        int iterations);
                        
    void solve_with_ranges(int hero_position, const std::vector<int>& board, 
                          const std::string& history, int iterations,
                          const Range& hero_range, const Range& villain_range,
                          int target_h1 = -1, int target_h2 = -1);
    
    // Get average strategy
    std::vector<float> get_strategy(const GameState& state, int player);
    
    // Merge results from another solver (for multi-threading)
    void merge(const OptimizedMCCFRSolver& other);
    
    // Memory statistics
    struct MemoryStats {
        size_t total_infosets;
        size_t pool_memory_bytes;
        size_t allocated_bytes;
        size_t pruned_count;
        
        void print() const;
    };
    
    MemoryStats get_memory_stats() const;
    
    // Prune low-value infosets
    void prune_infosets();

    void apply_cfr_enhancements(int current_iteration);
    
private:
    int total_iterations_ = 0;
    std::unordered_map<InfosetKey, CompactInfoSet, InfosetKeyHash> infosets_;
    InfoSetPool pool_;
    size_t pruned_count_ = 0;
    
    // Core MCCFR
    float mccfr(GameState state, int training_player, int iteration_weight);
    
    // Helpers
    InfosetKey get_infoset_key(const GameState& state, int player);
    std::vector<float> regret_match(const CompactInfoSet& infoset);
    int deal_random_card(const std::vector<bool>& used);
    float calculate_payoff(const GameState& state);
    
    // Get or create infoset
    CompactInfoSet& get_or_create_infoset(const InfosetKey& key, int num_actions);
};