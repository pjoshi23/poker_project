#pragma once
#include <vector>

// Returns a score for the best 5-card hand from the given cards
// Higher score = better hand
int get_hand_score(const std::vector<int>& cards);

// Evaluates a player's hand given their hole cards and board
int evaluate_hand(int card1, int card2, const int* board, int board_count);

enum DrawType {
    DRAW_NONE,
    DRAW_GUTSHOT,
    DRAW_OESD,
    DRAW_FLUSH,
    DRAW_MONSTER // Combo draw
};

// Returns the draw potential for a hand on a given board
DrawType get_draw_potential(int card1, int card2, const int* board, int board_count);