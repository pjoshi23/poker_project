#pragma once
#include <vector>
#include <string>
#include <cstdint>
#include <random>

// Game constants
const int STARTING_STACK = 100;
const int DECK_SIZE = 52;
const float BLIND_SB = 0.5f;
const float BLIND_BB = 1.0f;

// Bet sizing options (as % of pot)
const float BET_SIZES[] = {0.25f, 0.33f, 0.50f, 0.75f, 1.00f, 1.50f};
const int NUM_BET_SIZES = 6;

enum class Action {
    FOLD, 
    CHECK_CALL, 
    BET_25, 
    BET_33, 
    BET_50, 
    BET_75, 
    BET_POT, 
    BET_150, 
    ALL_IN
};

// Helper functions
std::string action_to_string(Action action);
std::string card_to_string(int card);
int parse_card(const std::string& card_str);

// Simple RNG
class SimpleRNG {
public:
    SimpleRNG(uint64_t seed = 12345) : engine(seed) {}
    int uniform_int(int min, int max) {
        std::uniform_int_distribution<int> dist(min, max);
        return dist(engine);
    }
    float uniform_float() {
        std::uniform_real_distribution<float> dist(0.0f, 1.0f);
        return dist(engine);
    }
private:
    std::mt19937_64 engine;
};

extern SimpleRNG rng;