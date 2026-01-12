#include "nlh.h"

SimpleRNG rng;

std::string action_to_string(Action action) {
    switch(action) {
        case Action::FOLD:       return "FOLD";
        case Action::CHECK_CALL: return "CHECK/CALL";
        case Action::BET_25:     return "BET 25%";
        case Action::BET_33:     return "BET 33%";
        case Action::BET_50:     return "BET 50%";
        case Action::BET_75:     return "BET 75%";
        case Action::BET_POT:    return "BET POT";
        case Action::BET_150:    return "BET 150%";
        case Action::ALL_IN:     return "ALL-IN";
        default:                 return "UNKNOWN";
    }
}

std::string card_to_string(int card) {
    if (card < 0 || card >= DECK_SIZE) return "??";
    
    const char ranks[] = "23456789TJQKA";
    const char suits[] = "cdhs";
    
    int rank = card % 13;
    int suit = card / 13;
    
    std::string result;
    result += ranks[rank];
    result += suits[suit];
    return result;
}

int parse_card(const std::string& s) {
    if (s.length() < 2) return -1;
    
    char rank_char = s[0];
    char suit_char = s[1];
    
    int rank = -1;
    if (rank_char >= '2' && rank_char <= '9') {
        rank = rank_char - '2';
    } else if (rank_char == 'T') {
        rank = 8;
    } else if (rank_char == 'J') {
        rank = 9;
    } else if (rank_char == 'Q') {
        rank = 10;
    } else if (rank_char == 'K') {
        rank = 11;
    } else if (rank_char == 'A') {
        rank = 12;
    }
    
    int suit = -1;
    if (suit_char == 'c') suit = 0;
    else if (suit_char == 'd') suit = 1;
    else if (suit_char == 'h') suit = 2;
    else if (suit_char == 's') suit = 3;
    
    if (rank == -1 || suit == -1) return -1;
    
    return suit * 13 + rank;
}