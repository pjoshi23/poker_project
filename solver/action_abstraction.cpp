#include "action_abstraction.h"
#include <algorithm>
#include <cmath>
#include "state.h"

float ActionAbstraction::get_spr(const GameState& state) {
    float my_stack = (state.acting_player == 0) ? state.p0_stack : state.p1_stack;
    float effective_pot = state.pot;
    
    // Avoid division by zero
    if (effective_pot < 0.01f) effective_pot = 0.01f;
    
    return my_stack / effective_pot;
}

bool ActionAbstraction::is_facing_bet(const GameState& state) {
    float my_invested = (state.acting_player == 0) ? 
                        state.p0_invested_this_round : state.p1_invested_this_round;
    float opp_invested = (state.acting_player == 0) ? 
                         state.p1_invested_this_round : state.p0_invested_this_round;
    
    return opp_invested > my_invested + 0.001f;
}

std::vector<Action> ActionAbstraction::get_abstract_actions(const GameState& state) {
    std::vector<Action> actions;
    
    if (state.is_terminal()) {
        return actions; // No actions at terminal states
    }
    
    float my_stack = (state.acting_player == 0) ? state.p0_stack : state.p1_stack;
    float opp_stack = (state.acting_player == 0) ? state.p1_stack : state.p0_stack;
    float my_invested = (state.acting_player == 0) ? 
                        state.p0_invested_this_round : state.p1_invested_this_round;
    float opp_invested = (state.acting_player == 0) ? 
                         state.p1_invested_this_round : state.p0_invested_this_round;
    float to_call = opp_invested - my_invested;
    
    bool facing_bet = is_facing_bet(state);
    float spr = get_spr(state);
    
    // Can't act with no stack
    if (my_stack <= 0.001f) return actions;
    
    // If opponent is all-in, only fold or call
    if (opp_stack <= 0.001f && to_call > 0.001f) {
        actions.push_back(Action::FOLD);
        actions.push_back(Action::CHECK_CALL);
        return actions;
    }
    
    // Can fold if facing a bet
    if (facing_bet) {
        actions.push_back(Action::FOLD);
    }
    
    // Can always check or call
    actions.push_back(Action::CHECK_CALL);
    
    // Determine bet/raise actions based on context
    if (to_call < my_stack - 0.01f && opp_stack > 0.01f) {
        float pot_after_call = state.pot + to_call;
        
        // PREFLOP (betting_round == 0)
        if (state.betting_round == 0) {
            // Preflop uses simpler sizing: ~3x BB or pot
            float raise_3x = pot_after_call * 1.0f; // Pot-sized = ~3x
            
            if (to_call + raise_3x < my_stack - 0.05f && 
                raise_3x < opp_stack - 0.05f) {
                actions.push_back(Action::BET_POT); // 3x raise
            }
            
            // All-in as option if not too deep
            if (spr < 3.0f && my_stack > 0.1f) {
                actions.push_back(Action::ALL_IN);
            }
        }
        // VERY LOW SPR (< 1.5) - All-in focused
        else if (spr < 1.5f) {
            if (my_stack > 0.1f) {
                actions.push_back(Action::ALL_IN);
            }
            
            // Maybe one smaller sizing
            float bet_half = pot_after_call * 0.5f;
            if (to_call + bet_half < my_stack - 0.05f && 
                bet_half < opp_stack - 0.05f) {
                actions.push_back(Action::BET_50);
            }
        }
        // LOW SPR (1.5 - 3.0) - Larger sizes + all-in
        else if (spr < 3.0f) {
            // 75% pot
            float bet_75 = pot_after_call * 0.75f;
            if (to_call + bet_75 < my_stack - 0.05f && 
                bet_75 < opp_stack - 0.05f) {
                actions.push_back(Action::BET_75);
            }
            
            // All-in
            if (my_stack > 0.1f) {
                actions.push_back(Action::ALL_IN);
            }
        }
        // MEDIUM SPR (3.0 - 8.0) - Standard postflop sizes
        else if (spr < 8.0f) {
            // 33% pot (small bet)
            float bet_33 = pot_after_call * 0.33f;
            if (to_call + bet_33 < my_stack - 0.05f && 
                bet_33 < opp_stack - 0.05f) {
                actions.push_back(Action::BET_33);
            }
            
            // 75% pot (standard bet)
            float bet_75 = pot_after_call * 0.75f;
            if (to_call + bet_75 < my_stack - 0.05f && 
                bet_75 < opp_stack - 0.05f) {
                actions.push_back(Action::BET_75);
            }
            
            // Pot-sized (large bet)
            float bet_pot = pot_after_call * 1.0f;
            if (to_call + bet_pot < my_stack - 0.05f && 
                bet_pot < opp_stack - 0.05f) {
                actions.push_back(Action::BET_POT);
            }
        }
        // DEEP SPR (> 8.0) - More granular sizing
        else {
            // 25% pot (probe)
            float bet_25 = pot_after_call * 0.25f;
            if (to_call + bet_25 < my_stack - 0.05f && 
                bet_25 < opp_stack - 0.05f) {
                actions.push_back(Action::BET_25);
            }
            
            // 50% pot (standard)
            float bet_50 = pot_after_call * 0.5f;
            if (to_call + bet_50 < my_stack - 0.05f && 
                bet_50 < opp_stack - 0.05f) {
                actions.push_back(Action::BET_50);
            }
            
            // Pot-sized (large)
            float bet_pot = pot_after_call * 1.0f;
            if (to_call + bet_pot < my_stack - 0.05f && 
                bet_pot < opp_stack - 0.05f) {
                actions.push_back(Action::BET_POT);
            }
        }
    }
    
    return actions;
}