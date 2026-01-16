#pragma once
#include "multiway.h"
#include "ranges.h"
#include "compact_infoset.h"
#include "infoset_pool.h"
#include "simd_utils.h"
#include "flat_hash_map.h"
#include <vector>
#include <thread>

// Multiway MCCFR Solver
class MultiwaySolver {
public:
    static constexpr int MIN_VISIT_COUNT = 10;
    static constexpr float REGRET_PRUNE_THRESHOLD = 0.01f;
    static constexpr int PRUNE_INTERVAL = 50000;
    
    // CFR enhancements
    static constexpr bool USE_CFR_PLUS = true;
    static constexpr bool USE_DISCOUNTING = true;
    static constexpr int DISCOUNT_INTERVAL = 10000;
    static constexpr float REGRET_DISCOUNT_ALPHA = 1.5f;
    static constexpr float STRATEGY_DISCOUNT_BETA = 0.5f;
    static constexpr int DISCOUNT_THRESHOLD = 50000;
    
    MultiwaySolver() = default;
    
    // Main solve function
    void solve_situation(int hero_card1, int hero_card2, int num_players, int hero_position,
                        const std::vector<int>& board, const std::string& history,
                        int iterations);
    
    // Get strategy for hero
    std::vector<float> get_strategy(const MultiwayGameState& state, int player);
    
    // Merge results from other solvers (threading)
    void merge(const MultiwaySolver& other);
    
    // Memory stats
    struct MemoryStats {
        size_t total_infosets;
        size_t pool_memory_bytes;
        size_t allocated_bytes;
        size_t pruned_count;
        void print() const;
    };
    MemoryStats get_memory_stats() const;
    
    void prune_infosets();
    void apply_cfr_enhancements(int current_iteration);
    
private:
    // OPTIMIZATION: Use FlatHashMap instead of std::unordered_map
    FlatHashMap<InfosetKey, CompactInfoSet, InfosetKeyHash> infosets_;
    InfoSetPool pool_;
    size_t pruned_count_ = 0;
    
    // Core MCCFR
    float mccfr(MultiwayGameState state, int training_player, int iteration_weight);
    
    // Helpers
    InfosetKey get_infoset_key(const MultiwayGameState& state, int player);
    std::vector<float> regret_match(const CompactInfoSet& infoset);
    int deal_random_card(const std::vector<bool>& used);
    CompactInfoSet& get_or_create_infoset(const InfosetKey& key, int num_actions);
};