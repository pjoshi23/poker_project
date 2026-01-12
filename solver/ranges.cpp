#include "ranges.h"
#include "ranges.h"
#include "evaluator.h"
#include <algorithm>
#include <sstream>

// Pre-computed hand strength ordering (simplified for heuristic)
// 0 = AA, 168 = 72o
// This function returns a score 0-168 where 168 is best (AA)
int get_hand_score(int c1, int c2) {
    int r1 = c1 / 4;
    int r2 = c2 / 4;
    if (r1 < r2) std::swap(r1, r2);
    
    // Suited?
    bool suited = (c1 % 4) == (c2 % 4);
    
    // Simple Sklansky-Chubukov-ish heuristic
    int gap = r1 - r2;
    int high = r1; // 0=2, 12=A
    int score = high * 10 + r2;
    if (suited) score += 20;
    if (r1 == r2) score += 50; // Pair
    
    return score;
}

Range Range::top_percent(float percent) {
    if (percent >= 1.0f) return Range::uniform();
    
    // Rank all 1326 hands
    std::vector<std::pair<int, int>> ranked_hands; // score, combo_idx
    
    Range r;
    for (int c1 = 0; c1 < 52; c1++) {
        for (int c2 = c1 + 1; c2 < 52; c2++) {
            int score = get_hand_score(c1, c2);
            int idx = c1 * 52 + c2;
            ranked_hands.push_back({score, idx});
        }
    }
    
    // Sort by score descending
    std::sort(ranked_hands.begin(), ranked_hands.end(), 
             [](const std::pair<int, int>& a, const std::pair<int, int>& b) {
                 return a.first > b.first;
             });
             
    int cutoff = (int)(percent * 1326);
    
    for (int i = 0; i < cutoff; i++) {
        r.weights[ranked_hands[i].second] = 1.0f;
    }
    
    return r;
}


void Range::filter_by_strength(const std::vector<int>& board, int min_score, float weak_mult) {
    if (board.empty()) return;
    
    // Convert board to array for evaluator
    int board_arr[5];
    for (size_t i = 0; i < board.size(); i++) board_arr[i] = board[i];
    
    for (int c1 = 0; c1 < 52; c1++) {
        for (int c2 = c1 + 1; c2 < 52; c2++) {
            int idx = c1 * 52 + c2;
            if (weights[idx] <= 0.0f) continue;
            
            // Check collisions
            bool collision = false;
            for (int b : board) {
                if (c1 == b || c2 == b) {
                    collision = true;
                    break;
                }
            }
            if (collision) {
                weights[idx] = 0.0f;
                continue;
            }
            
            int score = evaluate_hand(c1, c2, board_arr, board.size());
            if (score <= min_score) {
                // Check if it's a draw (smart bluff)
                DrawType draw = get_draw_potential(c1, c2, board_arr, board.size());
                if (draw == DRAW_MONSTER || draw == DRAW_FLUSH || draw == DRAW_OESD) {
                    // Keep strong draws at 100% weight (ideal semi-bluffs)
                    weights[idx] *= 1.0f; // No penalty
                } else if (draw == DRAW_GUTSHOT) {
                    // Keep gutshots at 50%
                    weights[idx] *= 0.5f;
                } else {
                    // Air / Weak
                    weights[idx] *= weak_mult;
                }
            }
        }
    }
}

// Estimate ranges based on history heuristic
void estimate_range(Range& r, int position, const std::string& history) {
    // Basic heuristics
    
    // Did player 3-bet? (Check history string)
    // A simplistic check: count raises
    int raises = 0;
    for (char c : history) {
        if (c == '|') break; // Only check preflop
        if (c == 'P' || c == 'o' || c == 's' || c == 'h' || c == 't' || c == 'q') raises++;
        if (c == 'C' && raises > 0) {
            // Player called a raise
            // Cap range: remove top 5% (AA/KK usually raise)
            // But this applies to specific player...
        }
    }
    
    // This requires parsing WHO did what, which is state-dependent.
    // The proper way is to replay the history and adjust ranges step-by-step.
    // That's complex.
    
    // Short-cut: Just look at total aggression.
    // If it's a 3-bet pot (history has multiple raises), tighten ranges significantly.
    
    // Assume: 
    // - Limp/Checks: Top 70%
    // - Single Raise: Top 25%
    // - 3-Bet: Top 8%
    // - 4-Bet+: Top 3%
    
    if (history.find("P") != std::string::npos || history.find("o") != std::string::npos) {
        // Assume aggressive action -> Top 20%
        r = Range::top_percent(0.20f);
    } else {
        // Passive/Unknown -> Top 50%
        r = Range::top_percent(0.50f); 
    }
}

Range Range::from_string(const std::string& range_str) {
    Range r;
    // Split by comma
    std::stringstream ss(range_str);
    std::string segment;
    while (std::getline(ss, segment, ',')) {
        // Trim whitespace
        segment.erase(0, segment.find_first_not_of(" \t\n\r"));
        size_t last = segment.find_last_not_of(" \t\n\r");
        if (last != std::string::npos)
             segment.erase(last + 1);

        if (segment == "random" || segment == "100%") return Range::uniform();
        
        bool plus = false;
        if (!segment.empty() && segment.back() == '+') {
            plus = true;
            segment.pop_back();
        }
        
        // Resolve this hand type
        int rank = get_hand_rank(segment);
        if (rank >= (int)HAND_ORDERING.size()) continue; // Invalid
        
        // For "plus", adding all hands with rank <= this rank (since 0 is AA)
        int target_rank = rank;
        
        for (int c1 = 0; c1 < 52; c1++) {
            for (int c2 = c1 + 1; c2 < 52; c2++) {
                // Generate string for this combo
                // e.g. "AKs"
                int r1 = c1 / 4;
                int r2 = c2 / 4;
                if (r1 < r2) std::swap(r1, r2);
                bool suited = (c1 % 4) == (c2 % 4);
                
                std::string s = "";
                s += card_to_string(r1 * 4)[0]; // Rank char
                s += card_to_string(r2 * 4)[0];
                if (r1 != r2) s += (suited ? 's' : 'o');
                
                int my_rank = get_hand_rank(s);
                
                if (plus) {
                    bool type_match = false;
                    if (segment.length() == 2) { // Pair
                         if (r1 == r2) type_match = true;
                    } else if (!segment.empty() && segment.back() == 's') {
                        if (suited) type_match = true;
                    } else if (!segment.empty() && segment.back() == 'o') {
                        if (!suited && r1 != r2) type_match = true;
                    }
                    
                    if (type_match && my_rank <= target_rank) {
                        r.weights[c1*52 + c2] = 1.0f;
                    }
                } else {
                    if (s == segment) {
                        r.weights[c1*52 + c2] = 1.0f;
                    }
                }
            }
        }
    }
    return r;
}

void Range::apply_cap(float percent_removed_top) {
    if (percent_removed_top <= 0.0f) return;
    std::vector<std::pair<int, int>> hand_scores;
    for(size_t i=0; i<weights.size(); ++i) {
        if(weights[i] > 0) {
             int c1 = i / 52;
             int c2 = i % 52;
             hand_scores.push_back({get_hand_score(c1, c2), (int)i});
        }
    }
    std::sort(hand_scores.begin(), hand_scores.end(), [](auto &a, auto &b){
        return a.first > b.first;
    });
    
    int count = hand_scores.size();
    int remove_count = (int)(count * percent_removed_top);
    for(int i=0; i<remove_count; ++i) {
        weights[hand_scores[i].second] = 0.0f;
    }
}

void Range::apply_floor(float percent_removed_bottom) {
    if (percent_removed_bottom <= 0.0f) return;
    std::vector<std::pair<int, int>> hand_scores;
    for(size_t i=0; i<weights.size(); ++i) {
        if(weights[i] > 0) {
             int c1 = i / 52;
             int c2 = i % 52;
             hand_scores.push_back({get_hand_score(c1, c2), (int)i});
        }
    }
    std::sort(hand_scores.begin(), hand_scores.end(), [](auto &a, auto &b){
        return a.first < b.first;
    });
    
    int count = hand_scores.size();
    int remove_count = (int)(count * percent_removed_bottom);
    for(int i=0; i<remove_count; ++i) {
        weights[hand_scores[i].second] = 0.0f;
    }
}
