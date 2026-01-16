#pragma once
#include "nlh.h"
#include <vector>
#include <array>

const int MAX_PLAYERS = 9;

// Multiway game state - optimized for minimal copying
struct MultiwayGameState {
    // Player cards
    int player_cards[MAX_PLAYERS][2];
    bool player_active[MAX_PLAYERS];
    int num_players;
    
    // Board
    int board[5];
    int board_count = 0;
    
    // Stacks and pot
    float pot = 0;
    float player_stacks[MAX_PLAYERS];
    float player_invested_this_round[MAX_PLAYERS];
    bool players_have_acted[MAX_PLAYERS];
    
    // Current state
    int betting_round = 0;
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
};

// Lightweight view for state transitions - avoids copying
struct GameStateView {
    const MultiwayGameState* parent;
    Action last_action;
    int acting_player_override;
    float pot_delta;
    float stack_deltas[MAX_PLAYERS];
    float invested_deltas[MAX_PLAYERS];
    bool has_overrides;
    
    GameStateView(const MultiwayGameState* p) 
        : parent(p), last_action(Action::CHECK_CALL), 
          acting_player_override(-1), pot_delta(0), has_overrides(false) {
        std::memset(stack_deltas, 0, sizeof(stack_deltas));
        std::memset(invested_deltas, 0, sizeof(invested_deltas));
    }
    
    // Materialize to full state only when needed
    MultiwayGameState materialize() const {
        MultiwayGameState state = *parent;
        if (has_overrides) {
            state.pot += pot_delta;
            for (int i = 0; i < MAX_PLAYERS; i++) {
                state.player_stacks[i] += stack_deltas[i];
                state.player_invested_this_round[i] += invested_deltas[i];
            }
            if (acting_player_override >= 0) {
                state.acting_player = acting_player_override;
            }
        }
        return state;
    }
    
    float get_pot() const { return parent->pot + pot_delta; }
    float get_stack(int player) const { return parent->player_stacks[player] + stack_deltas[player]; }
    int get_acting_player() const { return has_overrides && acting_player_override >= 0 ? acting_player_override : parent->acting_player; }
};

// Apply action - now returns view for lightweight operations
// When view is needed as full state, call .materialize()
MultiwayGameState apply_multiway_action(const MultiwayGameState& state, Action action);

// Calculate payoff
float calculate_multiway_payoff(const MultiwayGameState& state, int hero_id);