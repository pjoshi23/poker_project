#pragma once
#include "nlh.h"
#include <vector>

struct GameState;

class ActionAbstraction {
public:
    // Get abstracted action set for a given game state
    static std::vector<Action> get_abstract_actions(const GameState& state);
    
private:
    // Calculate effective stack-to-pot ratio
    static float get_spr(const GameState& state);
    
    // Check if player is facing a bet
    static bool is_facing_bet(const GameState& state);
};