#include "state.h"
#include <algorithm>
#include <cmath>
// #include "abstraction.h"
// #include "action_abstraction.h"

void GameState::add_history(char c) {
    // FNV-1a mix
    history_hash = (history_hash ^ static_cast<uint64_t>(c)) * 1099511628211ULL;
    history_count++;
    last_action = c;
}

void GameState::add_board(int card) {
    if (board_count < MAX_BOARD) {
        board[board_count++] = card;
        update_street_hashes();
    }
}

void GameState::update_street_hashes() {
    auto mix = [](uint64_t& h, uint64_t v) {
        h = (h ^ v) * 1099511628211ULL;
    };
        
    for (int p = 0; p < 2; p++) {
        uint64_t h = 14695981039346656037ULL;
        mix(h, betting_round);
            
        int c1 = (p == 0) ? p0_card1 : p1_card1;
        int c2 = (p == 0) ? p0_card2 : p1_card2;
        
        // Use abstraction instead of exact cards
        if (c1 != -1 && c2 != -1) {
            int bucket = HandAbstraction::get_bucket(c1, c2, board, board_count, betting_round);
            mix(h, bucket);
        }
        
        // Still include board cards
        for (int i = 0; i < board_count; i++) {
            mix(h, board[i]);
        }
        
        street_hashes[p] = h;
    }
}

bool GameState::is_terminal() const {
    // Someone folded
    if (last_action == 'F') {
        return true;
    }
    
    // Past river with action closed
    if (betting_round > 3) {
        return true;
    }
    
    // River complete with equal investments
    if (betting_round == 4 && board_count == 5 && 
        std::abs(p0_invested_this_round - p1_invested_this_round) < 0.001f) {
        return true;
    }
    
    return false;
}

bool GameState::is_chance_node() const {
    if (is_terminal()) return false;
    
    // Need to deal flop
    if (betting_round == 1 && board_count == 0) return true;
    
    // Need to deal turn
    if (betting_round == 2 && board_count == 3) return true;
    
    // Need to deal river
    if (betting_round == 3 && board_count == 4) return true;
    
    return false;
}

std::vector<Action> GameState::get_legal_actions() const {
    return ActionAbstraction::get_abstract_actions(*this);
}

GameState apply_action(const GameState& state, Action action) {
    GameState next = state;
    
    float my_stack = (state.acting_player == 0) ? state.p0_stack : state.p1_stack;
    float my_invested = (state.acting_player == 0) ? state.p0_invested_this_round : state.p1_invested_this_round;
    float opp_invested = (state.acting_player == 0) ? state.p1_invested_this_round : state.p0_invested_this_round;
    float to_call = opp_invested - my_invested;
    
    if (action == Action::FOLD) {
        next.add_history('F');
        return next;
    }
    
    if (action == Action::CHECK_CALL) {
        float amount = std::min(to_call, my_stack);
        
        if (state.acting_player == 0) {
            next.p0_stack -= amount;
            next.p0_invested_this_round += amount;
        } else {
            next.p1_stack -= amount;
            next.p1_invested_this_round += amount;
        }
        next.pot += amount;
        next.add_history(to_call < 0.001f ? 'k' : 'C');
        
        // Check if round closes
        bool round_closes = false;
        if (state.betting_round == 0) {
            // Preflop: BB closes action
            if (state.acting_player == 1 && std::abs(next.p0_invested_this_round - next.p1_invested_this_round) < 0.001f) {
                round_closes = true;
            }
        } else {
            // Postflop: IP player (p1) closes when equal
            if (state.acting_player == 1 && std::abs(next.p0_invested_this_round - next.p1_invested_this_round) < 0.001f) {
                round_closes = true;
            }
        }
        
        if (round_closes) {
            next.betting_round++;
            next.p0_invested_this_round = 0;
            next.p1_invested_this_round = 0;
            next.acting_player = 0;  // OOP acts first postflop
            next.update_street_hashes();
            
            // If we've completed all streets, mark as terminal
            if (next.betting_round > 3 && next.board_count == 5) {
                next.betting_round = 4;  // Signal showdown
                next.update_street_hashes();
            }
        } else {
            next.acting_player = 1 - state.acting_player;
        }
        
        return next;
    }
    
    if (action == Action::ALL_IN) {
        if (state.acting_player == 0) {
            next.p0_invested_this_round += my_stack;
            next.p0_stack = 0;
        } else {
            next.p1_invested_this_round += my_stack;
            next.p1_stack = 0;
        }
        next.pot += my_stack;
        next.add_history('A');
        next.acting_player = 1 - state.acting_player;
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
    
    if (state.acting_player == 0) {
        next.p0_invested_this_round += total_amount;
        next.p0_stack -= total_amount;
    } else {
        next.p1_invested_this_round += total_amount;
        next.p1_stack -= total_amount;
    }
    next.pot += total_amount;
    next.add_history(code);
    next.acting_player = 1 - state.acting_player;
    
    return next;
}