#include "state.h"
#include <algorithm>
#include <cmath>

void GameState::add_history(char c) {
    if (history_count < MAX_HISTORY) {
        history[history_count++] = c;
    }
}

void GameState::add_board(int card) {
    if (board_count < MAX_BOARD) {
        board[board_count++] = card;
    }
}

std::string GameState::history_str() const {
    return std::string(history, history_count);
}

bool GameState::is_terminal() const {
    // Someone folded
    if (history_count > 0 && history[history_count - 1] == 'F') {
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
    std::vector<Action> actions;
    
    // No actions at terminal states
    if (is_terminal()) return actions;
    
    float my_stack = (acting_player == 0) ? p0_stack : p1_stack;
    float opp_stack = (acting_player == 0) ? p1_stack : p0_stack;
    float my_invested = (acting_player == 0) ? p0_invested_this_round : p1_invested_this_round;
    float opp_invested = (acting_player == 0) ? p1_invested_this_round : p0_invested_this_round;
    float to_call = opp_invested - my_invested;
    
    // Can't act with no stack
    if (my_stack <= 0.001f) return actions;
    
    // If opponent is all-in, can only fold or call
    if (opp_stack <= 0.001f && to_call > 0.001f) {
        actions.push_back(Action::FOLD);
        actions.push_back(Action::CHECK_CALL);
        return actions;
    }
    
    // Can fold if facing a bet
    if (to_call > 0.001f) {
        actions.push_back(Action::FOLD);
    }
    
    // Can always check or call
    actions.push_back(Action::CHECK_CALL);
    
    // Can bet/raise if not all-in and opponent has stack
    if (to_call < my_stack - 0.01f && opp_stack > 0.01f) {
        float pot_after_call = pot + to_call;
        
        // Add bet sizes that fit in both stacks
        for (int i = 0; i < NUM_BET_SIZES; i++) {
            float bet_amount = pot_after_call * BET_SIZES[i];
            float total_cost = to_call + bet_amount;
            
            if (total_cost < my_stack - 0.05f && bet_amount < opp_stack - 0.05f) {
                Action bet_action;
                switch(i) {
                    case 0: bet_action = Action::BET_25; break;
                    case 1: bet_action = Action::BET_33; break;
                    case 2: bet_action = Action::BET_50; break;
                    case 3: bet_action = Action::BET_75; break;
                    case 4: bet_action = Action::BET_POT; break;
                    case 5: bet_action = Action::BET_150; break;
                }
                actions.push_back(bet_action);
            }
        }
        
        // Can always go all-in if we have more stack than opponent needs to call
        if (my_stack > 0.1f) {
            actions.push_back(Action::ALL_IN);
        }
    }
    
    return actions;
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
            
            // If we've completed all streets, mark as terminal
            if (next.betting_round > 3 && next.board_count == 5) {
                next.betting_round = 4;  // Signal showdown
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