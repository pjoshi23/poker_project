// multiway.h
#pragma once
#include "nlh.h"
#include <vector>
#include <array>

const int MAX_PLAYERS = 9;

// Multiway game state
struct MultiwayGameState {
    // Player cards
    int player_cards[MAX_PLAYERS][2];  // [player_id][card1/card2]
    bool player_active[MAX_PLAYERS];   // Is player still in hand?
    int num_players;
    
    // Board
    int board[5];
    int board_count = 0;
    
    // Stacks and pot
    float pot = 0;
    float player_stacks[MAX_PLAYERS];
    float player_invested_this_round[MAX_PLAYERS];
    
    // Current state
    int betting_round = 0;  // 0=preflop, 1=flop, 2=turn, 3=river
    int acting_player = 0;
    int num_active_players = 0;
    
    // Action history
    uint64_t history_hash = 14695981039346656037ULL;
    uint64_t street_hashes[MAX_PLAYERS];
    char last_action = '\0';
    
    MultiwayGameState(int num_players_);
    
    // Helper methods
    void add_history(char c);
    void add_board(int card);
    void update_street_hashes();
    void fold_player(int player_id);
    int get_next_active_player(int current);
    
    // Game logic
    bool is_terminal() const;
    bool is_chance_node() const;
    bool betting_round_complete() const;
    std::vector<Action> get_legal_actions() const;

    bool players_have_acted[MAX_PLAYERS];
};

// Apply action in multiway context
MultiwayGameState apply_multiway_action(const MultiwayGameState& state, Action action);

// Calculate payoff for multiway pot
float calculate_multiway_payoff(const MultiwayGameState& state, int hero_id);