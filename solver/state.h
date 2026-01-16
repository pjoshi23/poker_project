#pragma once
#include "nlh.h"
#include <vector>
#include <string>
#include "abstraction.h"
#include "action_abstraction.h"

const int MAX_BOARD = 5;
const int MAX_HISTORY = 64;

struct GameState {
    // Player cards
    int p0_card1 = -1, p0_card2 = -1;
    int p1_card1 = -1, p1_card2 = -1;
    
    // Board
    int board[MAX_BOARD];
    int board_count = 0;
    
    // Stacks and pot
    float pot = 0;
    float p0_stack = STARTING_STACK;
    float p1_stack = STARTING_STACK;
    
    // Current round tracking
    float p0_invested_this_round = 0;
    float p1_invested_this_round = 0;
    int betting_round = 0;  // 0=preflop, 1=flop, 2=turn, 3=river
    int acting_player = 0;
    
    // Optimized Action history
    uint64_t history_hash = 14695981039346656037ULL; 
    uint64_t street_hashes[2] = {14695981039346656037ULL, 14695981039346656037ULL};
    int history_count = 0;
    char last_action = '\0';
    
    // Helper methods
    void add_history(char c);
    void add_board(int card);
    void update_street_hashes(); // New helper to refresh cached hashes
    std::string history_str() const { return "HIDDEN"; } // No longer needed for key
    
    // Game logic
    bool is_terminal() const;
    bool is_chance_node() const;
    std::vector<Action> get_legal_actions() const;
};

// Lightweight view for state transitions
struct GameStateView {
    const GameState* parent;
    Action action;
    
    // Methods to get derived state without full copy if possible
    // (Implementation omitted for now as shrunken GameState is a good first step)
};

GameState apply_action(const GameState& state, Action action);