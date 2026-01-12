#pragma once
#include "state.h"
#include "ranges.h"
#include <unordered_map>
#include <vector>
#include <string>
#include <thread>
#include <mutex>

// Infoset key (hash of game situation)
struct InfosetKey {
    uint64_t cards_board;  // Cards + board hash
    uint64_t history;      // Action history hash
    
    bool operator==(const InfosetKey& other) const {
        return cards_board == other.cards_board && history == other.history;
    }
};

struct InfosetKeyHash {
    size_t operator()(const InfosetKey& k) const {
        return k.cards_board ^ (k.history + 0x9e3779b9 + (k.cards_board << 6) + (k.cards_board >> 2));
    }
};

// Information set - stores strategy and regrets
struct InfoSet {
    std::vector<float> regret;
    std::vector<float> strategy_sum;
    
    InfoSet(int num_actions) {
        regret.assign(num_actions, 0.0f);
        strategy_sum.assign(num_actions, 0.0f);
    }
};

// Main solver class
class MCCFRSolver {
public:
    MCCFRSolver() = default;
    

    // Solve a situation with explicit ranges
    void solve_situation(int hero_card1, int hero_card2, int hero_position,
                        const std::vector<int>& board, const std::string& history,
                        int iterations);
                        
    void solve_with_ranges(int hero_position, const std::vector<int>& board, 
                          const std::string& history, int iterations,
                          const Range& hero_range, const Range& villain_range,
                          int target_h1 = -1, int target_h2 = -1);
    
    // Get average strategy for a state
    std::vector<float> get_strategy(const GameState& state, int player);

    // Merge results from another solver (for multi-threading)
    void merge(const MCCFRSolver& other);
    
    // Accessor for internal map (needed for robust merge if private)
    const std::unordered_map<InfosetKey, InfoSet, InfosetKeyHash>& get_infosets() const { return infosets; }
    
private:
    std::unordered_map<InfosetKey, InfoSet, InfosetKeyHash> infosets;
    
    // Core MCCFR recursion
    float mccfr(GameState state, int training_player, int iteration_weight);
    
    // Helper functions
    InfosetKey get_infoset_key(const GameState& state, int player);
    std::vector<float> regret_match(const InfoSet& infoset);
    int deal_random_card(const std::vector<bool>& used);
    float calculate_payoff(const GameState& state);
};