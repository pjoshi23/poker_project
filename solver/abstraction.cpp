#include "abstraction.h"
#include <algorithm>
#include <cmath>

int HandAbstraction::get_bucket(int c1, int c2, const int* board, int board_count, int street) {
    if (street == 0) {
        // Preflop
        return get_preflop_bucket(c1, c2);
    } else if (street == 1) {
        // Flop
        return get_postflop_bucket(c1, c2, board, board_count, FLOP_BUCKETS);
    } else if (street == 2) {
        // Turn
        return get_postflop_bucket(c1, c2, board, board_count, TURN_BUCKETS);
    } else {
        // River
        return get_postflop_bucket(c1, c2, board, board_count, RIVER_BUCKETS);
    }
}

int HandAbstraction::get_preflop_bucket(int c1, int c2) {
    int r1 = c1 % 13; // rank (0=2, 12=A)
    int r2 = c2 % 13;
    int s1 = c1 / 13; // suit
    int s2 = c2 / 13;
    
    // Ensure r1 >= r2 for easier logic
    if (r1 < r2) std::swap(r1, r2);
    
    bool suited = (s1 == s2);
    bool pair = (r1 == r2);
    int gap = r1 - r2;
    
    // Premium: AA, KK, QQ, AKs
    if (pair && r1 >= 10) return (int)PreflopBucket::PREMIUM; // AA, KK, QQ
    if (r1 == 12 && r2 == 11 && suited) return (int)PreflopBucket::PREMIUM; // AKs
    
    // Very Strong: JJ, TT, AQs, AKo
    if (pair && r1 >= 8) return (int)PreflopBucket::VERY_STRONG; // JJ, TT
    if (r1 == 12 && r2 == 10 && suited) return (int)PreflopBucket::VERY_STRONG; // AQs
    if (r1 == 12 && r2 == 11 && !suited) return (int)PreflopBucket::VERY_STRONG; // AKo
    
    // Strong: 99-77, AJs, AQo, KQs
    if (pair && r1 >= 5 && r1 <= 7) return (int)PreflopBucket::STRONG; // 99-77
    if (r1 == 12 && r2 == 9 && suited) return (int)PreflopBucket::STRONG; // AJs
    if (r1 == 12 && r2 == 10 && !suited) return (int)PreflopBucket::STRONG; // AQo
    if (r1 == 11 && r2 == 10 && suited) return (int)PreflopBucket::STRONG; // KQs
    
    // Medium Pair: 66-22
    if (pair) return (int)PreflopBucket::MEDIUM_PAIR;
    
    // Medium Suited: ATs-A2s, KJs-KTs, QJs
    if (suited) {
        if (r1 == 12) return (int)PreflopBucket::MEDIUM_SUITED; // Any Ax suited
        if (r1 == 11 && r2 >= 8) return (int)PreflopBucket::MEDIUM_SUITED; // KJs, KTs
        if (r1 == 10 && r2 == 9) return (int)PreflopBucket::MEDIUM_SUITED; // QJs
    }
    
    // Medium Offsuit: AJo-ATo, KQo
    if (!suited) {
        if (r1 == 12 && r2 >= 8 && r2 <= 9) return (int)PreflopBucket::MEDIUM_OFFSUIT; // AJo, ATo
        if (r1 == 11 && r2 == 10) return (int)PreflopBucket::MEDIUM_OFFSUIT; // KQo
    }
    
    // Weak: Suited connectors, some broadway
    if (suited && gap <= 1) return (int)PreflopBucket::WEAK; // Suited connectors
    if (r1 >= 9 && r2 >= 8) return (int)PreflopBucket::WEAK; // Weak broadway
    
    // Everything else is trash
    return (int)PreflopBucket::TRASH;
}

float HandAbstraction::compute_hand_strength(int c1, int c2, const int* board, int board_count) {
    // Simple Monte Carlo equity estimation
    // Sample 100 random opponent hands and count wins
    
    int my_score = evaluate_hand(c1, c2, board, board_count);
    
    std::vector<bool> used(52, false);
    used[c1] = true;
    used[c2] = true;
    for (int i = 0; i < board_count; i++) {
        used[board[i]] = true;
    }
    
    // Collect available cards
    std::vector<int> available;
    for (int i = 0; i < 52; i++) {
        if (!used[i]) available.push_back(i);
    }
    
    if (available.size() < 2) return 1.0f; // Edge case
    
    // Sample opponent hands
    const int SAMPLES = 100;
    int wins = 0;
    int ties = 0;
    
    for (int trial = 0; trial < SAMPLES; trial++) {
        // Random opponent hand
        int idx1 = trial % available.size();
        int idx2 = (trial * 7 + 13) % available.size();
        if (idx1 == idx2) idx2 = (idx2 + 1) % available.size();
        
        int opp_c1 = available[idx1];
        int opp_c2 = available[idx2];
        
        int opp_score = evaluate_hand(opp_c1, opp_c2, board, board_count);
        
        if (my_score > opp_score) wins++;
        else if (my_score == opp_score) ties++;
    }
    
    return (wins + 0.5f * ties) / SAMPLES;
}

int HandAbstraction::get_postflop_bucket(int c1, int c2, const int* board, int board_count, int num_buckets) {
    // Equity-based bucketing
    float equity = compute_hand_strength(c1, c2, board, board_count);
    
    // Also consider hand type for better granularity
    int my_score = evaluate_hand(c1, c2, board, board_count);
    int hand_type = my_score >> 20; // Extract hand type (0=high card, 8=straight flush)
    
    // Combine equity and hand type
    // Strong made hands (trips+) get finer granularity
    float adjusted_equity = equity;
    
    if (hand_type >= 3) { // Trips or better
        // Use finer buckets in top 20%
        adjusted_equity = 0.8f + (equity - 0.8f) * 2.0f;
        adjusted_equity = std::min(0.99f, adjusted_equity);
    } else if (hand_type >= 1) { // Pair or better
        // Medium granularity for pairs/two-pair
        adjusted_equity = 0.5f + (equity - 0.5f) * 1.5f;
    }
    
    // Check for draws
    DrawType draw = get_draw_potential(c1, c2, board, board_count);
    if (draw == DRAW_MONSTER || draw == DRAW_FLUSH || draw == DRAW_OESD) {
        // Boost equity estimate for strong draws
        adjusted_equity += 0.15f;
    } else if (draw == DRAW_GUTSHOT) {
        adjusted_equity += 0.05f;
    }
    
    adjusted_equity = std::max(0.0f, std::min(0.999f, adjusted_equity));
    
    int bucket = (int)(adjusted_equity * num_buckets);
    return std::max(0, std::min(num_buckets - 1, bucket));
}