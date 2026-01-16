// multiway.cpp
#include "multiway.h"
#include "evaluator.h"
#include "abstraction.h"
#include "action_abstraction.h"
#include <algorithm>
#include <cmath>
#include <cstring>

MultiwayGameState::MultiwayGameState(int num_players_) 
    : num_players(num_players_), num_active_players(num_players_) {
    
    // Initialize all players
    for (int i = 0; i < MAX_PLAYERS; i++) {
        player_cards[i][0] = -1;
        player_cards[i][1] = -1;
        player_active[i] = (i < num_players);
        player_stacks[i] = STARTING_STACK;
        player_invested_this_round[i] = 0;
        street_hashes[i] = 14695981039346656037ULL;
    }
    
    board_count = 0;
    std::memset(board, -1, sizeof(board));
    
    // Post blinds
    if (num_players >= 2) {
        // Small blind (position 0)
        player_stacks[0] = STARTING_STACK - BLIND_SB;
        player_invested_this_round[0] = BLIND_SB;
        
        // Big blind (position 1)
        player_stacks[1] = STARTING_STACK - BLIND_BB;
        player_invested_this_round[1] = BLIND_BB;
        
        pot = BLIND_SB + BLIND_BB;
    }
    
    // Action starts UTG (position 2) preflop, or SB (position 0) postflop
    acting_player = (num_players > 2) ? 2 : 0;

    for (int i = 0; i < MAX_PLAYERS; i++) {
        players_have_acted[i] = false;
    }
}

void MultiwayGameState::add_history(char c) {
    history_hash = (history_hash ^ static_cast<uint64_t>(c)) * 1099511628211ULL;
    last_action = c;
}

void MultiwayGameState::add_board(int card) {
    if (board_count < 5) {
        board[board_count++] = card;
        update_street_hashes();
    }
}

void MultiwayGameState::update_street_hashes() {
    auto mix = [](uint64_t& h, uint64_t v) {
        h = (h ^ v) * 1099511628211ULL;
    };
    
    for (int p = 0; p < num_players; p++) {
        uint64_t h = 14695981039346656037ULL;
        mix(h, betting_round);
        
        int c1 = player_cards[p][0];
        int c2 = player_cards[p][1];
        
        // Use abstraction
        if (c1 != -1 && c2 != -1) {
            int bucket = HandAbstraction::get_bucket(c1, c2, board, board_count, betting_round);
            mix(h, bucket);
        }
        
        for (int i = 0; i < board_count; i++) {
            mix(h, board[i]);
        }
        
        street_hashes[p] = h;
    }
}

void MultiwayGameState::fold_player(int player_id) {
    player_active[player_id] = false;
    num_active_players--;
}

int MultiwayGameState::get_next_active_player(int current) {
    int next = (current + 1) % num_players;
    while (!player_active[next] && next != current) {
        next = (next + 1) % num_players;
    }
    return next;
}

bool MultiwayGameState::is_terminal() const {
    // Only one player left
    if (num_active_players <= 1) return true;
    
    // Someone folded and we're done
    if (last_action == 'F' && num_active_players == 1) return true;
    
    // Showdown reached
    if (betting_round >= 4 && board_count == 5) return true;
    
    return false;
}

bool MultiwayGameState::is_chance_node() const {
    if (is_terminal()) return false;
    
    if (betting_round == 1 && board_count == 0) return true;  // Deal flop
    if (betting_round == 2 && board_count == 3) return true;  // Deal turn
    if (betting_round == 3 && board_count == 4) return true;  // Deal river
    
    return false;
}

bool MultiwayGameState::betting_round_complete() const {
    if (num_active_players <= 1) return true;
    
    // Find highest investment this round
    float max_invested = 0;
    for (int i = 0; i < num_players; i++) {
        if (player_active[i]) {
            max_invested = std::max(max_invested, player_invested_this_round[i]);
        }
    }
    
    // Check if all active players have matched AND have acted
    for (int i = 0; i < num_players; i++) {
        if (!player_active[i]) continue;
        
        bool has_stack = player_stacks[i] > 0.01f;
        bool matched = std::abs(player_invested_this_round[i] - max_invested) < 0.01f;
        
        // Must have matched AND acted (or be all-in)
        if (has_stack && (!matched || !players_have_acted[i])) return false;
    }
    
    return true;
}

std::vector<Action> MultiwayGameState::get_legal_actions() const {
    std::vector<Action> actions;
    
    if (is_terminal()) return actions;
    if (!player_active[acting_player]) return actions;
    
    float my_stack = player_stacks[acting_player];
    float my_invested = player_invested_this_round[acting_player];
    
    // Find current bet to call
    float max_bet = 0;
    for (int i = 0; i < num_players; i++) {
        if (player_active[i]) {
            max_bet = std::max(max_bet, player_invested_this_round[i]);
        }
    }
    
    float to_call = max_bet - my_invested;
    bool facing_bet = to_call > 0.001f;
    
    if (my_stack <= 0.001f) return actions;
    
    // Can fold if facing a bet
    if (facing_bet) {
        actions.push_back(Action::FOLD);
    }
    
    // Can always check/call
    actions.push_back(Action::CHECK_CALL);
    
    // Use action abstraction for bet sizing (multiway-aware)
    if (to_call < my_stack - 0.01f) {
        float pot_after_call = pot + to_call;
        float spr = my_stack / std::max(0.01f, pot_after_call);
        
        // Multiway adjustment: fewer large bets, more conservative
        if (betting_round == 0) {
            // Preflop: standard raise
            float raise_amt = pot_after_call * 1.0f;
            if (to_call + raise_amt < my_stack - 0.05f) {
                actions.push_back(Action::BET_POT);
            }
            
            if (spr < 3.0f && my_stack > 0.1f) {
                actions.push_back(Action::ALL_IN);
            }
        } else {
            // Postflop multiway: smaller bets
            if (spr > 3.0f) {
                // 50% pot (standard multiway bet)
                float bet_50 = pot_after_call * 0.5f;
                if (to_call + bet_50 < my_stack - 0.05f) {
                    actions.push_back(Action::BET_50);
                }
                
                // Pot-sized (large bet)
                float bet_pot = pot_after_call * 1.0f;
                if (to_call + bet_pot < my_stack - 0.05f) {
                    actions.push_back(Action::BET_POT);
                }
            } else {
                // Low SPR: all-in focused
                actions.push_back(Action::ALL_IN);
            }
        }
    }
    
    return actions;
}

MultiwayGameState apply_multiway_action(const MultiwayGameState& state, Action action) {
    MultiwayGameState next = state;
    int acting = state.acting_player;

    next.players_have_acted[acting] = true;
    
    float my_stack = state.player_stacks[acting];
    float my_invested = state.player_invested_this_round[acting];
    
    // Find current bet to call
    float max_bet = 0;
    for (int i = 0; i < state.num_players; i++) {
        if (state.player_active[i]) {
            max_bet = std::max(max_bet, state.player_invested_this_round[i]);
        }
    }
    float to_call = max_bet - my_invested;
    
    if (action == Action::FOLD) {
        next.fold_player(acting);
        next.add_history('F');
        next.acting_player = next.get_next_active_player(acting);
        return next;
    }
    
    if (action == Action::CHECK_CALL) {
        float amount = std::min(to_call, my_stack);
        next.player_stacks[acting] -= amount;
        next.player_invested_this_round[acting] += amount;
        next.pot += amount;
        next.add_history(to_call < 0.001f ? 'k' : 'C');
        
        if (next.betting_round_complete()) {
            next.betting_round++;
            for (int i = 0; i < next.num_players; i++) {
                next.player_invested_this_round[i] = 0;
                next.players_have_acted[i] = false;
            }
            next.acting_player = next.get_next_active_player(-1); // Start from SB
            next.update_street_hashes();
        } else {
            next.acting_player = next.get_next_active_player(acting);
        }
        
        return next;
    }
    
    if (action == Action::ALL_IN) {
        next.player_invested_this_round[acting] += my_stack;
        next.pot += my_stack;
        next.player_stacks[acting] = 0;
        next.add_history('A');
        next.acting_player = next.get_next_active_player(acting);
        return next;
    }
    
    // Bet/Raise actions
    float bet_pct = 0;
    char code = '?';
    
    switch(action) {
        case Action::BET_25:  bet_pct = 0.25f; code = 'q'; break;
        case Action::BET_33:  bet_pct = 0.33f; code = 't'; break;
        case Action::BET_50:  bet_pct = 0.50f; code = 'h'; break;
        case Action::BET_75:  bet_pct = 0.75f; code = 's'; break;
        case Action::BET_POT: bet_pct = 1.00f; code = 'P'; break;
        case Action::BET_150: bet_pct = 1.50f; code = 'o'; break;
        default: break;
    }
    
    float pot_after_call = state.pot + to_call;
    float bet_amount = pot_after_call * bet_pct;
    float total_amount = std::min(to_call + bet_amount, my_stack);
    
    next.player_invested_this_round[acting] += total_amount;
    next.player_stacks[acting] -= total_amount;
    next.pot += total_amount;
    next.add_history(code);
    next.acting_player = next.get_next_active_player(acting);
    
    return next;
}

float calculate_multiway_payoff(const MultiwayGameState& state, int hero_id) {
    if (!state.player_active[hero_id]) {
        // Hero folded - lost investment
        return -(STARTING_STACK - state.player_stacks[hero_id]);
    }
    
    if (state.num_active_players == 1) {
        // Hero won by everyone folding
        return state.pot - (STARTING_STACK - state.player_stacks[hero_id]);
    }
    
    // Showdown - evaluate hands
    int hero_score = evaluate_hand(state.player_cards[hero_id][0], 
                                   state.player_cards[hero_id][1],
                                   state.board, state.board_count);
    
    int best_score = hero_score;
    std::vector<int> winners;
    winners.push_back(hero_id);
    
    for (int i = 0; i < state.num_players; i++) {
        if (i == hero_id || !state.player_active[i]) continue;
        
        int score = evaluate_hand(state.player_cards[i][0], 
                                 state.player_cards[i][1],
                                 state.board, state.board_count);
        
        if (score > best_score) {
            best_score = score;
            winners.clear();
            winners.push_back(i);
        } else if (score == best_score) {
            winners.push_back(i);
        }
    }
    
    // Check if hero wins or chops
    bool hero_wins = false;
    for (int w : winners) {
        if (w == hero_id) {
            hero_wins = true;
            break;
        }
    }
    
    if (hero_wins) {
        // Split pot among winners
        float share = state.pot / winners.size();
        return share - (STARTING_STACK - state.player_stacks[hero_id]);
    } else {
        // Hero lost
        return -(STARTING_STACK - state.player_stacks[hero_id]);
    }
}