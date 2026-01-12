#include "solver.h"
#include "evaluator.h"
#include <iostream>
#include <iomanip>
#include <cmath>
#include <algorithm>
#include <numeric>

void MCCFRSolver::merge(const MCCFRSolver& other) {
    for (const auto& pair : other.infosets) {
        const InfosetKey& key = pair.first;
        const InfoSet& other_info = pair.second;
        
        // Find or create in this
        if (infosets.find(key) == infosets.end()) {
            // New infoset, just copy
            infosets.insert(pair);
        } else {
            // Accumulate
            InfoSet& my_info = infosets.at(key);
            for (size_t i = 0; i < my_info.regret.size(); i++) {
                my_info.regret[i] += other_info.regret[i];
                my_info.strategy_sum[i] += other_info.strategy_sum[i];
            }
        }
    }
}
InfosetKey MCCFRSolver::get_infoset_key(const GameState& state, int player) {
    // Hash cards and board
    uint64_t cards_hash = 14695981039346656037ULL;
    
    auto mix = [](uint64_t& h, uint64_t v) {
        h = (h ^ v) * 1099511628211ULL;
    };
    
    // Add betting round
    mix(cards_hash, state.betting_round);
    
    // Add player's cards (sorted)
    int c1 = (player == 0) ? state.p0_card1 : state.p1_card1;
    int c2 = (player == 0) ? state.p0_card2 : state.p1_card2;
    if (c1 > c2) std::swap(c1, c2);
    mix(cards_hash, c1);
    mix(cards_hash, c2);
    
    // Add board cards
    for (int i = 0; i < state.board_count; i++) {
        mix(cards_hash, state.board[i]);
    }
    
    // Hash action history
    uint64_t hist_hash = 14695981039346656037ULL;
    for (int i = 0; i < state.history_count; i++) {
        mix(hist_hash, state.history[i]);
    }
    
    return {cards_hash, hist_hash};
}

std::vector<float> MCCFRSolver::regret_match(const InfoSet& infoset) {
    int n = infoset.regret.size();
    std::vector<float> strategy(n);
    
    float sum_positive_regret = 0;
    for (float r : infoset.regret) {
        sum_positive_regret += std::max(0.0f, r);
    }
    
    if (sum_positive_regret > 0) {
        for (int i = 0; i < n; i++) {
            strategy[i] = std::max(0.0f, infoset.regret[i]) / sum_positive_regret;
        }
    } else {
        // Uniform strategy
        for (int i = 0; i < n; i++) {
            strategy[i] = 1.0f / n;
        }
    }
    
    return strategy;
}

int MCCFRSolver::deal_random_card(const std::vector<bool>& used) {
    std::vector<int> available;
    for (int c = 0; c < DECK_SIZE; c++) {
        if (!used[c]) available.push_back(c);
    }
    
    if (available.empty()) return -1;
    
    int idx = rng.uniform_int(0, available.size() - 1);
    return available[idx];
}

float MCCFRSolver::calculate_payoff(const GameState& state) {
    // Check for fold
    if (state.history_count > 0 && state.history[state.history_count - 1] == 'F') {
        // Last action was a fold - previous acting player folded
        // Need to determine who folded based on who acted last
        int folder = state.acting_player;  // acting_player not switched after fold action
        
        if (folder == 0) {
            // Player 0 folded, player 1 wins
            return -(STARTING_STACK - state.p0_stack);
        } else {
            // Player 1 folded, player 0 wins
            return (STARTING_STACK - state.p1_stack);
        }
    }
    
    // Showdown - evaluate hands
    int p0_score = evaluate_hand(state.p0_card1, state.p0_card2, state.board, state.board_count);
    int p1_score = evaluate_hand(state.p1_card1, state.p1_card2, state.board, state.board_count);
    
    if (p0_score > p1_score) {
        return (STARTING_STACK - state.p1_stack);
    } else if (p1_score > p0_score) {
        return -(STARTING_STACK - state.p0_stack);
    } else {
        return 0.0f;  // Tie
    }
}

float MCCFRSolver::mccfr(GameState state, int training_player, int iteration_weight) {
    // Terminal node
    if (state.is_terminal()) {
        float payoff = calculate_payoff(state);
        // Return from training player's perspective
        return (training_player == 0) ? payoff : -payoff;
    }
    
    // Chance node - deal cards
    if (state.is_chance_node()) {
        std::vector<bool> used(DECK_SIZE, false);
        
        // Mark used cards
        if (state.p0_card1 != -1) {
            used[state.p0_card1] = true;
            used[state.p0_card2] = true;
        }
        if (state.p1_card1 != -1) {
            used[state.p1_card1] = true;
            used[state.p1_card2] = true;
        }
        for (int i = 0; i < state.board_count; i++) {
            used[state.board[i]] = true;
        }
        
        // Deal appropriate number of cards
        int cards_to_deal = 0;
        if (state.betting_round == 1 && state.board_count == 0) {
            cards_to_deal = 3;  // Flop
        } else if (state.betting_round == 2 && state.board_count == 3) {
            cards_to_deal = 1;  // Turn
        } else if (state.betting_round == 3 && state.board_count == 4) {
            cards_to_deal = 1;  // River
        }
        
        for (int i = 0; i < cards_to_deal; i++) {
            int card = deal_random_card(used);
            if (card == -1) {
                std::cerr << "ERROR: Cannot deal card!" << std::endl;
                return 0.0f;
            }
            state.add_board(card);
            used[card] = true;
        }
        
        state.p0_invested_this_round = 0;
        state.p1_invested_this_round = 0;
        state.acting_player = 0;  // OOP acts first postflop
        
        // Continue recursion
        return mccfr(state, training_player, iteration_weight);
    }
    
    // Decision node
    int acting_player = state.acting_player;
    std::vector<Action> legal_actions = state.get_legal_actions();
    
    if (legal_actions.empty()) {
        if (state.betting_round >= 4 || (state.betting_round == 3 && state.board_count == 5)) {
            float payoff = calculate_payoff(state);
            return (training_player == 0) ? payoff : -payoff;
        }
        
        // Advance to next round
        GameState next_state = state;
        next_state.betting_round++;
        next_state.p0_invested_this_round = 0;
        next_state.p1_invested_this_round = 0;
        next_state.acting_player = 0;
        
        return mccfr(next_state, training_player, iteration_weight);
    }
    
    // Get or create infoset
    InfosetKey key = get_infoset_key(state, acting_player);
    
    if (infosets.find(key) == infosets.end()) {
        infosets.emplace(key, InfoSet(legal_actions.size()));
    }
    
    InfoSet& infoset = infosets.at(key);
    std::vector<float> strategy = regret_match(infoset);
    
    if (acting_player == training_player) {
        // Training player: update strategy sum, explore all actions, update regrets
        
        // Accumulate strategy (this is the average strategy we're learning)
        for (size_t i = 0; i < strategy.size(); i++) {
            infoset.strategy_sum[i] += strategy[i] * iteration_weight;
        }
        
        // Explore all actions
        std::vector<float> action_values(legal_actions.size());
        float node_value = 0;
        
        for (size_t i = 0; i < legal_actions.size(); i++) {
            GameState next_state = apply_action(state, legal_actions[i]);
            action_values[i] = mccfr(next_state, training_player, iteration_weight);
            node_value += strategy[i] * action_values[i];
        }
        
        // Update regrets (from current player's perspective)
        for (size_t i = 0; i < legal_actions.size(); i++) {
            float regret = action_values[i] - node_value;
            infoset.regret[i] = std::max(0.0f, infoset.regret[i] + regret);
        }
        
        return node_value;
    } else {
        // Opponent: sample one action according to strategy (don't update anything)
        float r = rng.uniform_float();
        int action_idx = 0;
        float cumulative = 0;
        
        for (size_t i = 0; i < strategy.size(); i++) {
            cumulative += strategy[i];
            if (r < cumulative) {
                action_idx = i;
                break;
            }
        }
        
        GameState next_state = apply_action(state, legal_actions[action_idx]);
        return mccfr(next_state, training_player, iteration_weight);
    }
}

std::vector<float> MCCFRSolver::get_strategy(const GameState& state, int player) {
    InfosetKey key = get_infoset_key(state, player);
    
    if (infosets.find(key) == infosets.end()) {
        std::vector<Action> legal = state.get_legal_actions();
        return std::vector<float>(legal.size(), 1.0f / legal.size());
    }
    
    const InfoSet& infoset = infosets.at(key);
    std::vector<float> strategy(infoset.strategy_sum.size());
    
    float sum = 0;
    for (float s : infoset.strategy_sum) {
        sum += s;
    }
    
    if (sum > 0) {
        for (size_t i = 0; i < strategy.size(); i++) {
            strategy[i] = infoset.strategy_sum[i] / sum;
        }
    } else {
        // Fallback to uniform
        for (size_t i = 0; i < strategy.size(); i++) {
            strategy[i] = 1.0f / strategy.size();
        }
    }
    
    return strategy;
}


void MCCFRSolver::solve_situation(int hero_card1, int hero_card2, int hero_position,
                                   const std::vector<int>& board, const std::string& history,
                                   int iterations) {
    // Heuristic Range Estimation
    // Instead of uniform random, we estimate ranges based on history
    
    // Simple heuristic for now:
    // If lots of action (raises), ranges are tight (Top 20%)
    // If passive, ranges are wide (Top 70%)
    
    // We can count "Raise" actions using simple char counting for now
    // In future this should use full state replay
    int aggression_score = 0;
    for (char c : history) {
        if (c == 'P' || c == 'o' || c == 's' || c == 'h' || c == 't' || c == 'q' || c == 'A') aggression_score++;
    }
    
    float percentile = 0.80f; // Default wide
    if (aggression_score >= 1) percentile = 0.30f;
    if (aggression_score >= 2) percentile = 0.15f;
    if (aggression_score >= 3) percentile = 0.08f;
    
    std::cout << "Heuristic: Detected aggression score " << aggression_score 
              << ", assigning Top " << (int)(percentile*100) << "% ranges." << std::endl;

    Range hero_range = Range::top_percent(percentile);
    Range villain_range = Range::top_percent(percentile);
    
    // Postflop Filtering
    // If there is betting history on the board, filter for made hands
    if (!board.empty() && aggression_score >= 1) {
        // If someone bet, they likely have at least a pair
        // Filter weak hands (bluffing/drawing hands given small weight 0.1)
        hero_range.filter_by_strength(board, SCORE_PAIR, 0.1f);
        villain_range.filter_by_strength(board, SCORE_PAIR, 0.1f);
        std::cout << "Heuristic: Postflop aggression + Board -> Filtered ranges for Pair+ (10% bluffs)" << std::endl;
    }
    
    // Ensure Hero's specific hand is in their range (otherwise we can't solve for it!)
    // We force the weight of the specific hand to be non-zero
    hero_range.set_weight(hero_card1, hero_card2, 1.0f);
    
    solve_with_ranges(hero_position, board, history, iterations, 
                     hero_range, villain_range, hero_card1, hero_card2);
}

void MCCFRSolver::solve_with_ranges(int hero_position, const std::vector<int>& board, 
                                   const std::string& history, int iterations,
                                   const Range& hero_range, const Range& villain_range,
                                   int target_h1, int target_h2) {
                                   
    std::cout << "=== Solving Situation (Range Based) ===" << std::endl;
    if (target_h1 != -1) {
        std::cout << "Target Hand: " << card_to_string(target_h1) << card_to_string(target_h2) << std::endl;
    }
    std::cout << "Position: " << hero_position << std::endl;
    std::cout << "Board: ";
    for (int c : board) std::cout << card_to_string(c);
    if (board.empty()) std::cout << "-";
    std::cout << std::endl;
    std::cout << "History: " << (history.empty() ? "-" : history) << std::endl;
    std::cout << "Iterations: " << iterations << std::endl;
    std::cout << std::endl;
    
    // Build base state - start preflop
    GameState base_state;
    base_state.pot = BLIND_SB + BLIND_BB;
    base_state.p0_stack = STARTING_STACK - BLIND_SB;
    base_state.p1_stack = STARTING_STACK - BLIND_BB;
    base_state.p0_invested_this_round = BLIND_SB;
    base_state.p1_invested_this_round = BLIND_BB;
    base_state.betting_round = 0;  // Start preflop
    base_state.acting_player = 0;
    
    // Apply action history
    std::vector<std::string> rounds;
    std::string current_round = "";
    for (char c : history) {
        if (c == '|') {
            if (!current_round.empty()) {
                rounds.push_back(current_round);
                current_round = "";
            }
        } else {
            current_round += c;
        }
    }
    if (!current_round.empty()) {
        rounds.push_back(current_round);
    }
    
    for (size_t round_idx = 0; round_idx < rounds.size(); round_idx++) {
        const std::string& round_actions = rounds[round_idx];
        if (round_idx > 0) {
            base_state.betting_round = round_idx;
            base_state.p0_invested_this_round = 0;
            base_state.p1_invested_this_round = 0;
            base_state.acting_player = 0;
        }
        
        for (char c : round_actions) {
            Action action;
            switch(c) {
                case 'F': action = Action::FOLD; break;
                case 'k': case 'C': action = Action::CHECK_CALL; break;
                case 'q': action = Action::BET_25; break;
                case 't': action = Action::BET_33; break;
                case 'h': action = Action::BET_50; break;
                case 's': action = Action::BET_75; break;
                case 'P': action = Action::BET_POT; break;
                case 'o': action = Action::BET_150; break;
                case 'A': action = Action::ALL_IN; break;
                default: continue;
            }
            base_state = apply_action(base_state, action);
        }
    }
    
    // Add board cards
    for (int card : board) {
        base_state.add_board(card);
    }
    
    // Auto-advance round if board implies it
    if (board.size() >= 3 && base_state.betting_round < 1) base_state.betting_round = 1;
    if (board.size() >= 4 && base_state.betting_round < 2) base_state.betting_round = 2;
    if (board.size() >= 5 && base_state.betting_round < 3) base_state.betting_round = 3;
    
    // Multi-threading Setup
    int num_threads = std::thread::hardware_concurrency();
    if (num_threads == 0) num_threads = 4; // Fallback
    
    // For small iterations, don't bother threading (overhead)
    if (iterations < 1000) num_threads = 1;
    
    std::cout << "Training with " << num_threads << " threads (" << iterations << " iterations total)..." << std::endl;

    std::vector<std::thread> threads;
    std::vector<MCCFRSolver> thread_solvers(num_threads);
    
    int iters_per_thread = iterations / num_threads;
    
    auto thread_task = [&](int thread_id, int my_iters) {
        // Each thread works on its own solver instance (thread_solvers[thread_id])
        // It needs its own RNG
        SimpleRNG my_rng(thread_id + 12345); // Seed with ID
        
        // Progress reporting only for thread 0 to avoid clutter
        int report_interval = std::max(1, my_iters / 20);
        
        for (int i = 0; i < my_iters; i++) {
             if (thread_id == 0 && i % report_interval == 0) {
                // Approximate progress
                float global_progress = (float)i / my_iters * 100.0f;
                // std::cout << "  Progress: " << std::fixed << std::setprecision(1) << global_progress << "%" << std::endl;
                 // Note: cout is not thread-safe without mutex, but since only thread 0 prints, it's mostly fine
                 // Ideally use a mutex if strict safety needed.
            }
            
            // 1. Sample hands for Hero and Villain
            // Hero: P0, Villain: P1
            // or if hero_position=1, swap. 
            // The range object is position agnostic (just a distribution), but we need to deal cards to P0/P1.
            
            std::vector<bool> dead_cards(52, false);
            // Mark board cards dead?
            // Since we're dealing Preflop or Postflop, board cards are already known/fixed
            // So we shouldn't deal them to players.
            // But wait, the BOARD in "solve_situation" is the *real* board.
            // The state will have this board.
            // So yes, mark them dead.
            for (int c : board) dead_cards[c] = true;
            
            // Sample Hero
            std::pair<int, int> hero_hand;
            if (target_h1 != -1 && target_h2 != -1) {
                // If we are solving for a specific hand (legacy mode or specific request), 
                // we sort of want to force it sometimes? 
                // BUT "solve_with_ranges" assumes range training.
                // The passed 'hero_range' should already have the correct distribution (maybe 100% on specific hand).
                // Just sample from range.
                hero_hand = hero_range.sample(my_rng, dead_cards);
            } else {
                 hero_hand = hero_range.sample(my_rng, dead_cards);
            }
            
            if (hero_hand.first == -1) continue; // Should not happen unless range empty
            
            // Mark hero cards dead for villain
            dead_cards[hero_hand.first] = true;
            dead_cards[hero_hand.second] = true;
            
            // Sample Villain
            std::pair<int, int> villain_hand = villain_range.sample(my_rng, dead_cards);
            if (villain_hand.first == -1) continue;

            // Setup state
            GameState iter_state = base_state;
            
            // Assign cards based on position
            if (hero_position == 0) {
                iter_state.p0_card1 = hero_hand.first;
                iter_state.p0_card2 = hero_hand.second;
                iter_state.p1_card1 = villain_hand.first;
                iter_state.p1_card2 = villain_hand.second;
            } else {
                iter_state.p1_card1 = hero_hand.first;
                iter_state.p1_card2 = hero_hand.second;
                iter_state.p0_card1 = villain_hand.first;
                iter_state.p0_card2 = villain_hand.second;
            }
            
            // Run CFR
            // Training player alternates
            // Iteration weight: use i (linear averaging)
            // Note: Since we split iterations, 'i' is smaller.
            // This might affect linear averaging weight? 
            // Yes, i should be global iteration index for perfect linear averaging.
            // int global_i = thread_id * iters_per_thread + i;
            // But 'i' just needs to grow. Local 'i' is fine as long as consistent.
            
            int iter_weight = std::max(1, i);
            thread_solvers[thread_id].mccfr(iter_state, i % 2, iter_weight);
        }
    };
    
    // Launch threads
    for (int t = 0; t < num_threads; t++) {
        threads.emplace_back(thread_task, t, iters_per_thread);
    }
    
    // Join threads
    for (auto& t : threads) {
        if (t.joinable()) t.join();
    }
    
    // Merge results
    std::cout << "Merging " << num_threads << " thread results..." << std::endl;
    for (int t = 0; t < num_threads; t++) {
        this->merge(thread_solvers[t]);
    }
    std::cout << "Training complete! Infosets: " << infosets.size() << std::endl;
    
    // Output Strategy for Target Hand
    if (target_h1 != -1) {
        GameState display_state = base_state;
        if (hero_position == 0) {
            display_state.p0_card1 = target_h1;
            display_state.p0_card2 = target_h2;
        } else {
            display_state.p1_card1 = target_h1;
            display_state.p1_card2 = target_h2;
        }
        
        // If chance node, deal random future cards to show strategy
        if (display_state.is_chance_node()) {
             // Just sample one outcome for display purposes
             // (Ideally we would average, but single sample suffices to show actions)
             std::vector<bool> used(DECK_SIZE, false);
             used[target_h1] = true; used[target_h2] = true;
             for(int c : board) used[c] = true;
             // dummy opponent cards
             int o1 = deal_random_card(used); used[o1] = true;
             int o2 = deal_random_card(used);
             
             int dealing = 0;
             if (display_state.betting_round == 1) dealing = 3;
             else if (display_state.betting_round == 2) dealing = 1;
             else if (display_state.betting_round == 3) dealing = 1;
             
             for(int k=0; k<dealing; k++) {
                 int c = deal_random_card(used);
                 display_state.add_board(c);
                 used[c] = true;
             }
             display_state.betting_round++;
             display_state.p0_invested_this_round = 0;
             display_state.p1_invested_this_round = 0;
             display_state.acting_player = 0;
        }
        
        std::vector<float> strategy = get_strategy(display_state, hero_position);
        std::vector<Action> legal = display_state.get_legal_actions();
        
        std::cout << "=== Strategy for " << card_to_string(target_h1) << card_to_string(target_h2) << " ===" << std::endl;
        for (size_t i = 0; i < legal.size(); i++) {
            std::cout << std::left << std::setw(15) << action_to_string(legal[i])
                      << ": " << std::fixed << std::setprecision(1) 
                      << (strategy[i] * 100) << "%" << std::endl;
        }
    }
}