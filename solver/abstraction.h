// abstraction.h
#pragma once
#include <vector>
#include <cstdint>
#include "evaluator.h"

// Number of buckets per street
const int PREFLOP_BUCKETS = 8;
const int FLOP_BUCKETS = 50;
const int TURN_BUCKETS = 50;
const int RIVER_BUCKETS = 50;

// Preflop hand categories
enum class PreflopBucket {
    PREMIUM = 0,    // AA, KK, QQ, AKs (top 1%)
    VERY_STRONG,    // JJ, TT, AQs, AKo (1-3%)
    STRONG,         // 99-77, AJs, AQo, KQs (3-8%)
    MEDIUM_PAIR,    // 66-22 (8-15%)
    MEDIUM_SUITED,  // ATs-A2s, KJs-KTs, QJs (15-25%)
    MEDIUM_OFFSUIT, // AJo-ATo, KQo (25-35%)
    WEAK,           // Suited connectors, weak broadway (35-60%)
    TRASH           // Everything else (60-100%)
};

class HandAbstraction {
public:
    // Get bucket index for given street and hand
    static int get_bucket(int c1, int c2, const int* board, int board_count, int street);
    
    // Preflop bucketing (deterministic based on hand strength)
    static int get_preflop_bucket(int c1, int c2);
    
    // Postflop bucketing (equity-based)
    static int get_postflop_bucket(int c1, int c2, const int* board, int board_count, int num_buckets);
    
private:
    // Compute approximate equity against random hands
    static float compute_hand_strength(int c1, int c2, const int* board, int board_count);
    
    // Get hand rank for preflop (0=best, 168=worst)
    static int get_hand_rank(int c1, int c2);
};