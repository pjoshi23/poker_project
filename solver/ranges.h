#pragma once
#include <vector>
#include <string>
#include <random>
#include <algorithm>
#include <iostream>
#include <map>
#include "nlh.h"
#include "evaluator.h" // Needed for hand ranking

// Hand Ranking for top X% range construction
// We use a simple ordering based on equity vs random hand
// This is a simplified static table method
const std::vector<std::string> HAND_ORDERING = {
    "AA", "KK", "QQ", "JJ", "AKs", "TT", "AKo", "AQs", "99", "AJs", "88", "ATs", "AQo", "77", 
    "KQs", "KJs", "AJo", "ATo", "QJs", "KTs", "QTs", "JTs", "66", "KQo", "KJo", "QJo", "JTo", 
    "A9s", "A8s", "A7s", "A6s", "A5s", "A4s", "A3s", "A2s", "K9s", "Q9s", "J9s", "T9s", "55", 
    "KTo", "QTo", "J9o", "T9o", "44", "33", "22", "K9o", "Q9o", "J8o", "T8o", "98o", "87o"
    // Truncated for brevity, logic will handle full ordering dynamically if needed
};

// Map hand string (e.g. "AKs") to canonical index for ordering
// Map hand string (e.g. "AKs") to canonical index for ordering
inline int get_hand_rank(const std::string& hand) {
    auto it = std::find(HAND_ORDERING.begin(), HAND_ORDERING.end(), hand);
    if (it != HAND_ORDERING.end()) {
        return std::distance(HAND_ORDERING.begin(), it);
    }
    return HAND_ORDERING.size(); // Not found (worst rank)
}

// Score constants
const int SCORE_PAIR = 1 << 20;
const int SCORE_TWO_PAIR = 2 << 20;
const int SCORE_TRIPS = 3 << 20;

class Range {
public:
    // Store weights for pairs c1, c2 where c1 < c2
    std::vector<float> weights;

    Range() {
        weights.resize(52 * 52, 0.0f);
    }

    static Range uniform() {
        Range r;
        for (int c1 = 0; c1 < 52; c1++) {
            for (int c2 = c1 + 1; c2 < 52; c2++) {
                r.weights[c1 * 52 + c2] = 1.0f;
            }
        }
        return r;
    }
    
    // Create a range from top X percent of hands
    static Range top_percent(float percent);
    
    // Create a range from a string like "JJ+, AKs"
    static Range from_string(const std::string& range_str);

    // Filter range: keep only hands consistent with previous action
    // "cap" = exclude top X% (e.g. call vs raises often caps you)
    // "floor" = exclude bottom X% (e.g. raise filters out trash)
    void apply_cap(float percent_removed_top);
    void apply_floor(float percent_removed_bottom);

    // Filter range depending on board texture
    // Hands with score < min_score have their weight multiplied by weak_mult
    // This allows keeping *some* bluffs but heavily favoring value
    void filter_by_strength(const std::vector<int>& board, int min_score, float weak_mult = 0.0f);

    std::pair<int, int> sample(SimpleRNG& rng, const std::vector<bool>& dead_cards) const {
        for (int i = 0; i < 100; i++) {
            int c1 = rng.uniform_int(0, 51);
            int c2 = rng.uniform_int(0, 51);
            if (c1 == c2) continue;
            if (c1 > c2) std::swap(c1, c2);
            
            if (weights[c1 * 52 + c2] > 0.0f) {
                if (!dead_cards[c1] && !dead_cards[c2]) {
                    return {c1, c2};
                }
            }
        }
        
        // Fallback
        std::vector<std::pair<int, int>> candidates;
        for (int c1 = 0; c1 < 52; c1++) {
            if (dead_cards[c1]) continue;
            for (int c2 = c1 + 1; c2 < 52; c2++) {
                if (dead_cards[c2]) continue;
                if (weights[c1 * 52 + c2] > 0.0f) {
                    candidates.push_back({c1, c2});
                }
            }
        }
        
        if (candidates.empty()) return {-1, -1};
        int idx = rng.uniform_int(0, candidates.size() - 1);
        return candidates[idx];
    }
    
    // Set weight for specific cards
    void set_weight(int c1, int c2, float w) {
        if (c1 > c2) std::swap(c1, c2);
        weights[c1 * 52 + c2] = w;
    }
};

// Helper for parsing card strings to indices
struct HandCombo {
    int c1, c2;
    std::string str; // "AhKs"
    std::string type; // "AKs", "AKo", "AA"
    float rank; // Equity score
};

