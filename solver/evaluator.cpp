#include "evaluator.h"
#include <algorithm>

int calculate_straight_rank(const std::vector<int>& unique_ranks) {
    if (unique_ranks.size() < 5) return -1;
    for (size_t i = 0; i <= unique_ranks.size() - 5; i++) {
        if (unique_ranks[i] - unique_ranks[i + 4] == 4) return unique_ranks[i];
    }
    bool hasA = false;
    for (int r : unique_ranks) if (r == 12) hasA = true;
    if (hasA) {
        bool has5432 = true;
        for (int w = 0; w < 4; w++) {
            bool found = false;
            for (int r : unique_ranks) if (r == w) found = true;
            if (!found) has5432 = false;
        }
        if (has5432) return 3;
    }
    return -1;
}

int get_hand_score(const std::vector<int>& cards) {
    std::vector<int> sorted_cards = cards;
    std::sort(sorted_cards.rbegin(), sorted_cards.rend());
    
    int suits[4] = {0};
    for (int c : cards) suits[c / 13]++;
    int flush_suit = -1;
    for (int i = 0; i < 4; i++) if (suits[i] >= 5) flush_suit = i;
    
    std::vector<int> flush_cards;
    if (flush_suit != -1) {
        for (int c : sorted_cards) if (c / 13 == flush_suit) flush_cards.push_back(c % 13);
    }
    
    std::vector<int> all_ranks;
    for (int c : sorted_cards) all_ranks.push_back(c % 13);
    std::vector<int> unique_ranks;
    if (!all_ranks.empty()) unique_ranks.push_back(all_ranks[0]);
    for (size_t i = 1; i < all_ranks.size(); i++) {
        if (all_ranks[i] != all_ranks[i - 1]) unique_ranks.push_back(all_ranks[i]);
    }
    
    if (!flush_cards.empty()) {
        int str_flush_high = calculate_straight_rank(flush_cards);
        if (str_flush_high != -1) return (8 << 20) | str_flush_high;
    }
    
    int counts[13] = {0};
    for (int c : sorted_cards) counts[c % 13]++;
    int quads = -1, trips = -1, pair1 = -1, pair2 = -1;
    for (int r = 12; r >= 0; r--) {
        if (counts[r] == 4 && quads == -1) quads = r;
        else if (counts[r] == 3) {
            if (trips == -1) trips = r;
            else if (pair1 == -1) pair1 = r;
        }
        else if (counts[r] == 2) {
            if (pair1 == -1) pair1 = r;
            else if (pair2 == -1) pair2 = r;
        }
    }
    
    if (quads != -1) {
        for (int r = 12; r >= 0; r--) if (r != quads && counts[r] > 0) return (7 << 20) | (quads << 10) | r;
    }
    if (trips != -1 && pair1 != -1) return (6 << 20) | (trips << 10) | pair1;
    if (!flush_cards.empty()) {
        int score = 0;
        for (int i = 0; i < 5; i++) score = (score << 4) | flush_cards[i];
        return (5 << 20) | score;
    }
    int str_high = calculate_straight_rank(unique_ranks);
    if (str_high != -1) return (4 << 20) | str_high;
    if (trips != -1) {
        int k1 = -1, k2 = -1;
        for (int r = 12; r >= 0; r--) {
            if (r != trips && counts[r] > 0) {
                if (k1 == -1) k1 = r;
                else if (k2 == -1) { k2 = r; break; }
            }
        }
        return (3 << 20) | (trips << 8) | (k1 << 4) | k2;
    }
    if (pair1 != -1 && pair2 != -1) {
        int k = -1;
        for (int r = 12; r >= 0; r--) if (r != pair1 && r != pair2 && counts[r] > 0) { k = r; break; }
        return (2 << 20) | (pair1 << 8) | (pair2 << 4) | k;
    }
    if (pair1 != -1) {
        int k1 = -1, k2 = -1, k3 = -1;
        for (int r = 12; r >= 0; r--) {
            if (r != pair1 && counts[r] > 0) {
                if (k1 == -1) k1 = r;
                else if (k2 == -1) k2 = r;
                else if (k3 == -1) { k3 = r; break; }
            }
        }
        return (1 << 20) | (pair1 << 12) | (k1 << 8) | (k2 << 4) | k3;
    }
    int score = 0;
    for (int i = 0; i < 5; i++) score = (score << 4) | (sorted_cards[i] % 13);
    return score;
}

int evaluate_hand(int c1, int c2, const int* board, int board_count) {
    std::vector<int> cards;
    cards.reserve(7);
    for (int i = 0; i < board_count; i++) cards.push_back(board[i]);
    cards.push_back(c1);
    cards.push_back(c2);
    return get_hand_score(cards);
}

DrawType get_draw_potential(int card1, int card2, const int* board, int board_count) {
    if (board_count < 3) return DRAW_NONE;

    std::vector<int> cards;
    for (int i = 0; i < board_count; i++) cards.push_back(board[i]);
    cards.push_back(card1);
    cards.push_back(card2);
    
    // Sort descending
    std::sort(cards.rbegin(), cards.rend());
    
    bool flush_draw = false;
    int suits[4] = {0};
    for (int c : cards) suits[c / 13]++;
    for (int i = 0; i < 4; i++) {
        if (suits[i] == 4) flush_draw = true; // 4 to a flush
    }
    
    // Straight Draw
    std::vector<int> ranks;
    for (int c : cards) ranks.push_back(c % 13);
    std::sort(ranks.begin(), ranks.end());
    auto last = std::unique(ranks.begin(), ranks.end());
    ranks.erase(last, ranks.end());
    
    // Add Ace as low (rank -1) for A-2-3-4
    bool has_ace = false;
    for (int r : ranks) if (r == 12) has_ace = true;
    if (has_ace) ranks.insert(ranks.begin(), -1);
    
    bool oesd = false;
    bool gutshot = false;
    
    // Check windows of 5 cards (or 4 cards if we wrap around)
    // Actually simpler: iterate all subsets of 4 cards
    // If max - min == 3 -> OESD (e.g. 5,6,7,8)
    // If max - min == 4 -> Gutshot (e.g. 5,6,8,9)
    // We need to be careful not to count made straights as draws
    
    // Better logic: count how many cards in a window of 5 ranks
    for (int i = -1; i <= 8; i++) { // Windows starting at -1(A) to 8(8..Q)
        int count = 0;
        // Check window [i, i+4]
        for (int r : ranks) {
            if (r >= i && r <= i + 4) count++;
        }
        if (count == 4) {
            // We have 4 cards in a 5-card window.
            // Check if it's open ended.
            // OESD means we have [x, x+1, x+2, x+3] (consecutive)
            int found_mask = 0;
            for (int r : ranks) {
                if (r >= i && r <= i+4) found_mask |= (1 << (r-i));
            }
            
            // Patterns for 5-bit window:
            // 11110 (missing high), 01111 (missing low) -> OESD (unless high/low is invalid rank)
            // 10111, 11011, 11101 -> Gutshot
            
            if (found_mask == 15 || found_mask == 30) { // 01111 or 11110
               if (i == -1 || i == 8) gutshot = true; // End of range is effectively gutshot
               else oesd = true; 
            } else {
                gutshot = true;
            }
        }
    }
    
    // Priority
    if (flush_draw && oesd) return DRAW_MONSTER;
    if (flush_draw) return DRAW_FLUSH;
    if (oesd) return DRAW_OESD;
    if (gutshot) return DRAW_GUTSHOT;
    
    return DRAW_NONE;
}
