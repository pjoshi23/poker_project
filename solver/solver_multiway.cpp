// solver_multiway.cpp
#include "solver_multiway.h"
#include "evaluator.h"
#include "multiway.h"
#include <iostream>
#include <iomanip>
#include <chrono>
#include <cmath>
#include <algorithm>

extern volatile sig_atomic_t g_interrupted;
extern SimpleRNG rng;

void MultiwaySolver::MemoryStats::print() const {
    std::cout << "\n=== Memory Statistics ===" << std::endl;
    std::cout << "Total Infosets: " << total_infosets << std::endl;
    std::cout << "Pool Memory: " << (pool_memory_bytes / 1024.0 / 1024.0) << " MB" << std::endl;
    std::cout << "Allocated: " << (allocated_bytes / 1024.0 / 1024.0) << " MB" << std::endl;
    std::cout << "Pruned Infosets: " << pruned_count << std::endl;
}

MultiwaySolver::MemoryStats MultiwaySolver::get_memory_stats() const {
    MemoryStats stats;
    stats.total_infosets = infosets_.size();
    stats.pool_memory_bytes = pool_.get_memory_usage();
    stats.allocated_bytes = pool_.get_allocated_bytes();
    stats.pruned_count = pruned_count_;
    return stats;
}

void MultiwaySolver::prune_infosets() {
    size_t before = infosets_.size();
    auto it = infosets_.begin();
    while (it != infosets_.end()) {
        auto pair = *it;
        if (!pair.second.should_keep(MIN_VISIT_COUNT, REGRET_PRUNE_THRESHOLD)) {
            it = infosets_.erase(it);
            pruned_count_++;
        } else {
            ++it;
        }
    }
    size_t after = infosets_.size();
    if (before > after) {
        std::cout << "  [PRUNE] Removed " << (before - after) << " infosets ("
                  << std::fixed << std::setprecision(1)
                  << (100.0 * (before - after) / before) << "%)" << std::endl;
    }
}

void MultiwaySolver::apply_cfr_enhancements(int current_iteration) {
    if (USE_CFR_PLUS) {
        for (auto it = infosets_.begin(); it != infosets_.end(); ++it) {
            auto pair = *it;
            CompactInfoSet& infoset = pair.second;
            simd::AlignedFloats regrets;
            infoset.decompress_regrets(regrets.ptr());
            for (int i = 0; i < infoset.num_actions; i++) {
                if (regrets[i] < 0.0f) regrets[i] = 0.0f;
            }
            simd::compress_batch(regrets.ptr(), infoset.regret, 
                               infoset.num_actions, infoset.regret_scale);
        }
    }
    
    if (USE_DISCOUNTING && current_iteration > DISCOUNT_THRESHOLD) {
        float t_ratio = (float)current_iteration / DISCOUNT_THRESHOLD;
        float regret_discount = std::pow(t_ratio, REGRET_DISCOUNT_ALPHA);
        float strategy_discount = std::pow(t_ratio, STRATEGY_DISCOUNT_BETA);
        
        for (auto it = infosets_.begin(); it != infosets_.end(); ++it) {
            auto pair = *it;
            CompactInfoSet& infoset = pair.second;
            
            simd::AlignedFloats regrets;
            infoset.decompress_regrets(regrets.ptr());
            for (int i = 0; i < infoset.num_actions; i++) {
                regrets[i] /= regret_discount;
            }
            simd::compress_batch(regrets.ptr(), infoset.regret, 
                               infoset.num_actions, infoset.regret_scale);
            
            simd::AlignedFloats sums;
            infoset.decompress_strategy_sums(sums.ptr());
            for (int i = 0; i < infoset.num_actions; i++) {
                sums[i] /= strategy_discount;
            }
            simd::compress_batch(sums.ptr(), infoset.strategy_sum, 
                               infoset.num_actions, infoset.strategy_scale);
        }
        
        std::cout << "  [DISCOUNT] Applied at iteration " << current_iteration << std::endl;
    }
}

CompactInfoSet& MultiwaySolver::get_or_create_infoset(const InfosetKey& key, int num_actions) {
    auto it = infosets_.find(key);
    if (it != infosets_.end()) {
        auto pair = *it;
        return pair.second;
    }
    
    size_t needed = CompactInfoSet::memory_size(num_actions);
    void* mem = pool_.allocate(needed);
    
    CompactInfoSet new_infoset;
    new_infoset.init(num_actions, mem);
    
    infosets_[key] = new_infoset;
    return infosets_[key];
}

void MultiwaySolver::merge(const MultiwaySolver& other) {
    std::cout << "  [MERGE] Merging " << other.infosets_.size() << " infosets..." << std::endl;
    
    size_t merged = 0, created = 0;
    
    for (auto it = other.infosets_.begin(); it != other.infosets_.end(); ++it) {
        auto pair = *it;
        const InfosetKey& key = pair.first;
        const CompactInfoSet& other_info = pair.second;
        
        if (infosets_.find(key) == infosets_.end()) {
            CompactInfoSet& my_info = get_or_create_infoset(key, other_info.num_actions);
            for (int i = 0; i < other_info.num_actions; i++) {
                my_info.set_regret(i, other_info.get_regret(i));
                my_info.add_strategy_sum(i, other_info.get_strategy_sum(i));
            }
            my_info.visit_count = other_info.visit_count;
            created++;
        } else {
            CompactInfoSet& my_info = infosets_[key];
            for (int i = 0; i < my_info.num_actions; i++) {
                float r = my_info.get_regret(i) + other_info.get_regret(i);
                my_info.set_regret(i, r);
                my_info.add_strategy_sum(i, other_info.get_strategy_sum(i));
            }
            my_info.visit_count += other_info.visit_count;
            merged++;
        }
    }
    
    std::cout << "  [MERGE] Created " << created << " new, merged " << merged << " existing" << std::endl;
}

InfosetKey MultiwaySolver::get_infoset_key(const MultiwayGameState& state, int player) {
    return {state.street_hashes[player], state.history_hash};
}

std::vector<float> MultiwaySolver::regret_match(const CompactInfoSet& infoset) {
    int n = infoset.num_actions;
    std::vector<float> strategy(n);
    
    simd::AlignedFloats regrets_f;
    infoset.decompress_regrets(regrets_f.ptr());
    simd::regret_match(regrets_f.ptr(), strategy.data(), n);
    
    return strategy;
}

int MultiwaySolver::deal_random_card(const std::vector<bool>& used) {
    std::vector<int> available;
    for (int c = 0; c < 52; c++) {
        if (!used[c]) available.push_back(c);
    }
    if (available.empty()) return -1;
    return available[rng.uniform_int(0, available.size() - 1)];
}

float MultiwaySolver::mccfr(MultiwayGameState state, int training_player, int iteration_weight) {
    if (state.is_terminal()) {
        return calculate_multiway_payoff(state, training_player);
    }
    
    if (state.is_chance_node()) {
        std::vector<bool> used(52, false);
        
        // Mark dealt cards as used
        for (int p = 0; p < state.num_players; p++) {
            if (state.player_cards[p][0] != -1) used[state.player_cards[p][0]] = true;
            if (state.player_cards[p][1] != -1) used[state.player_cards[p][1]] = true;
        }
        for (int i = 0; i < state.board_count; i++) {
            used[state.board[i]] = true;
        }
        
        // Deal cards
        int cards_to_deal = 0;
        if (state.betting_round == 1 && state.board_count == 0) cards_to_deal = 3;
        else if (state.betting_round == 2 && state.board_count == 3) cards_to_deal = 1;
        else if (state.betting_round == 3 && state.board_count == 4) cards_to_deal = 1;
        
        for (int i = 0; i < cards_to_deal; i++) {
            int card = deal_random_card(used);
            if (card == -1) return 0.0f;
            state.add_board(card);
            used[card] = true;
        }
        
        // Reset for new betting round
        for (int p = 0; p < state.num_players; p++) {
            state.player_invested_this_round[p] = 0;
        }
        state.acting_player = state.get_next_active_player(-1);
        
        return mccfr(state, training_player, iteration_weight);
    }
    
    // Check if betting round is complete
    if (state.betting_round_complete()) {
        if (state.betting_round >= 3 && state.board_count == 5) {
            return calculate_multiway_payoff(state, training_player);
        }
        
        MultiwayGameState next_state = state;
        next_state.betting_round++;
        for (int p = 0; p < next_state.num_players; p++) {
            next_state.player_invested_this_round[p] = 0;
        }
        next_state.acting_player = next_state.get_next_active_player(-1);
        
        return mccfr(next_state, training_player, iteration_weight);
    }
    
    int acting_player = state.acting_player;
    std::vector<Action> legal_actions = state.get_legal_actions();
    
    if (legal_actions.empty()) {
        return calculate_multiway_payoff(state, training_player);
    }
    
    InfosetKey key = get_infoset_key(state, acting_player);
    CompactInfoSet& infoset = get_or_create_infoset(key, legal_actions.size());
    infoset.increment_visits();
    
    std::vector<float> strategy = regret_match(infoset);
    
    if (acting_player == training_player) {
        // Training player: explore all actions
        infoset.add_strategy_sums_batch(strategy.data(), (float)iteration_weight);
        
        std::vector<float> action_values(legal_actions.size());
        float node_value = 0;
        
        for (size_t i = 0; i < legal_actions.size(); i++) {
            MultiwayGameState next_state = apply_multiway_action(state, legal_actions[i]);
            action_values[i] = mccfr(next_state, training_player, iteration_weight);
            node_value += strategy[i] * action_values[i];
        }
        
        simd::AlignedFloats regrets_to_add;
        for (size_t i = 0; i < legal_actions.size(); i++) {
            regrets_to_add[i] = action_values[i] - node_value;
        }
        infoset.add_regrets_batch(regrets_to_add.ptr());
        
        return node_value;
    } else {
        // Opponent: sample one action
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
        
        MultiwayGameState next_state = apply_multiway_action(state, legal_actions[action_idx]);
        return mccfr(next_state, training_player, iteration_weight);
    }
}

std::vector<float> MultiwaySolver::get_strategy(const MultiwayGameState& state, int player) {
    MultiwayGameState state_copy = state;
    state_copy.update_street_hashes();
    
    InfosetKey key = get_infoset_key(state_copy, player);
    
    if (infosets_.find(key) == infosets_.end()) {
        std::vector<Action> legal = state.get_legal_actions();
        return std::vector<float>(legal.size(), 1.0f / legal.size());
    }
    
    const CompactInfoSet& infoset = infosets_[key];
    int n = infoset.num_actions;
    std::vector<float> strategy(n);
    
    simd::AlignedFloats sums_f;
    infoset.decompress_strategy_sums(sums_f.ptr());
    
    float sum = simd::sum_positive(sums_f.ptr(), n);
    simd::normalize_positive(sums_f.ptr(), strategy.data(), n, sum);
    
    return strategy;
}

void MultiwaySolver::solve_situation(int hero_card1, int hero_card2, int num_players, 
                                     int hero_position, const std::vector<int>& board, 
                                     const std::string& history, int iterations) {
    std::cout << "[INIT] Starting multiway solver..." << std::endl;
    std::cout << "[INIT] Players: " << num_players << ", Hero position: " << hero_position << std::endl;
    std::cout << "[INIT] Hero cards: " << card_to_string(hero_card1) << card_to_string(hero_card2) << std::endl;
    
    // Create base state
    MultiwayGameState base_state(num_players);
    
    // Add board cards
    for (int card : board) {
        base_state.add_board(card);
    }

    std::cout << "[INIT] Board: ";
    if (board.empty()) {
        std::cout << "none (preflop)" << std::endl;
    } else {
        for (int c : board) std::cout << card_to_string(c) << " ";
        std::cout << std::endl;
    }
    
    // Parse and apply action history
    std::vector<int> aggression_by_player(num_players, 0);
    int total_raises = 0;

    if (!history.empty()) {
        std::cout << "[HISTORY] Parsing action sequence: " << history << std::endl;
        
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
        
        std::cout << "[HISTORY] Found " << rounds.size() << " betting rounds" << std::endl;
        
        // DON'T reset betting_round here - it's already set based on board
        int history_round = 0; // Track which round in history we're parsing
        int current_player_tracker = (num_players > 2) ? 2 : 0;
        
        for (size_t round_idx = 0; round_idx < rounds.size(); round_idx++) {
            const std::string& round_actions = rounds[round_idx];
            std::cout << "[HISTORY] Round " << round_idx << ": " << round_actions << std::endl;
            
            // Track betting round transitions
            if (round_idx > 0) {
                for (int p = 0; p < num_players; p++) {
                    base_state.player_invested_this_round[p] = 0;
                }
                base_state.acting_player = 0; // OOP acts first postflop
            }
            
            for (char c : round_actions) {
                Action action;
                bool is_aggressive = false;
                
                switch(c) {
                    case 'F': action = Action::FOLD; break;
                    case 'k': case 'C': action = Action::CHECK_CALL; break;
                    case 'q': action = Action::BET_25; is_aggressive = true; break;
                    case 't': action = Action::BET_33; is_aggressive = true; break;
                    case 'h': action = Action::BET_50; is_aggressive = true; break;
                    case 's': action = Action::BET_75; is_aggressive = true; break;
                    case 'P': action = Action::BET_POT; is_aggressive = true; break;
                    case 'o': action = Action::BET_150; is_aggressive = true; break;
                    case 'A': action = Action::ALL_IN; is_aggressive = true; break;
                    default: continue;
                }
                
                // Store who is acting BEFORE we apply the action
                int acting_player_id = base_state.acting_player;
                
                // Track aggression for current acting player
                if (is_aggressive) {
                    aggression_by_player[acting_player_id]++;
                    total_raises++;
                    std::cout << "[DEBUG] Player " << acting_player_id << " made aggressive action '" 
                            << c << "', aggression_by_player: [";
                    for (int p = 0; p < num_players; p++) {
                        std::cout << aggression_by_player[p];
                        if (p < num_players - 1) std::cout << ", ";
                    }
                    std::cout << "]" << std::endl;
                } else {
                    std::cout << "[DEBUG] Player " << acting_player_id << " made passive action '" 
                            << c << "', aggression_by_player: [";
                    for (int p = 0; p < num_players; p++) {
                        std::cout << aggression_by_player[p];
                        if (p < num_players - 1) std::cout << ", ";
                    }
                    std::cout << "]" << std::endl;
                }
                
                // Now apply the action (this updates acting_player in the returned state)
                base_state = apply_multiway_action(base_state, action);
                
                std::cout << "[DEBUG] After action, next acting player: " << base_state.acting_player << std::endl;
            }
        }

        std::cout << "[HISTORY] Final pot: " << base_state.pot << std::endl;
        std::cout << "[HISTORY] Total raises: " << total_raises << std::endl;
        std::cout << "[HISTORY] Acting player: " << base_state.acting_player << std::endl;
    }

    // NOW set betting round based on board (AFTER history parsing)
    if (board.size() == 3) base_state.betting_round = 1;  // Flop
    else if (board.size() == 4) base_state.betting_round = 2;  // Turn  
    else if (board.size() == 5) base_state.betting_round = 3;  // River
    else base_state.betting_round = 0;  // Preflop

    std::cout << "[INIT] Betting round: " << base_state.betting_round << std::endl;
    
    // Create ranges based on action history
    std::vector<Range> player_ranges(num_players);
    
    for (int i = 0; i < num_players; i++) {
        float range_pct = 0.50f; // Default: top 50%
        
        // Tighten range based on aggression
        int player_aggression = aggression_by_player[i];
        
        if (player_aggression == 0) {
            // Passive player (checked or called only)
            range_pct = 0.50f;
        } else if (player_aggression == 1) {
            // Single raise
            range_pct = 0.20f;
        } else if (player_aggression == 2) {
            // 3-bet
            range_pct = 0.08f;
        } else if (player_aggression >= 3) {
            // 4-bet+
            range_pct = 0.03f;
        }
        
        // Also consider total action in hand
        if (total_raises >= 4) {
            // Very aggressive action overall - tighten everyone
            range_pct *= 0.5f;
        } else if (total_raises >= 2) {
            range_pct *= 0.7f;
        }
        
        std::cout << "[RANGES] Player " << i << ": Top " 
                  << (int)(range_pct * 100) << "% (aggression: " 
                  << player_aggression << ")" << std::endl;
        
        player_ranges[i] = Range::top_percent(range_pct);
        
        // Filter by board strength if postflop
        if (!board.empty()) {
            player_ranges[i].filter_by_strength(board, SCORE_PAIR, 0.1f);
        }
    }
    
    // Ensure hero hand is in range
    player_ranges[hero_position].set_weight(hero_card1, hero_card2, 1.0f);
    
    std::cout << "[RANGES] Hero hand weight set to 100%" << std::endl;
    std::cout << "[TRAINING] Starting with " << iterations << " iterations..." << std::endl;
    
    int num_threads = std::min(std::thread::hardware_concurrency(), 8u);
    if (iterations < 1000) num_threads = 1;
    
    std::vector<std::thread> threads;
    std::vector<MultiwaySolver> thread_solvers(num_threads);
    int iters_per_thread = iterations / num_threads;
    
    auto training_start = std::chrono::high_resolution_clock::now();
    
    auto thread_task = [&](int thread_id, int my_iters) {
        SimpleRNG my_rng(thread_id + 12345);
        
        for (int i = 0; i < my_iters; i++) {
            if (g_interrupted) break;
            
            // Sample hands for ALL players
            std::vector<bool> dead_cards(52, false);
            for (int c : board) dead_cards[c] = true;
            
            MultiwayGameState iter_state = base_state;
            bool sampling_failed = false;
            
            for (int p = 0; p < num_players; p++) {
                std::pair<int, int> hand = player_ranges[p].sample(my_rng, dead_cards);
                if (hand.first == -1) {
                    sampling_failed = true;
                    break;
                }
                iter_state.player_cards[p][0] = hand.first;
                iter_state.player_cards[p][1] = hand.second;
                dead_cards[hand.first] = true;
                dead_cards[hand.second] = true;
            }
            
            if (sampling_failed) continue;
            
            iter_state.update_street_hashes();
            
            int iter_weight = std::max(1, i);
            thread_solvers[thread_id].mccfr(iter_state, hero_position, iter_weight);
            
            // Periodic maintenance
            if (thread_id == 0 && i > 0 && i % PRUNE_INTERVAL == 0) {
                thread_solvers[thread_id].prune_infosets();
            }
            if (thread_id == 0 && i > 0 && i % DISCOUNT_INTERVAL == 0) {
                thread_solvers[thread_id].apply_cfr_enhancements(i * num_threads);
            }
        }
    };
    
    for (int t = 0; t < num_threads; t++) {
        threads.emplace_back(thread_task, t, iters_per_thread);
    }
    
    for (auto& thread : threads) {
        thread.join();
    }
    
    auto training_end = std::chrono::high_resolution_clock::now();
    auto training_duration = std::chrono::duration_cast<std::chrono::seconds>(training_end - training_start).count();
    
    std::cout << "\n[MERGE] Merging thread results..." << std::endl;
    for (int t = 0; t < num_threads; t++) {
        this->merge(thread_solvers[t]);
    }
    
    std::cout << "[PRUNE] Final pruning..." << std::endl;
    prune_infosets();
    
    auto stats = get_memory_stats();
    stats.print();
    
    std::cout << "\n✅ Training complete!" << std::endl;
    std::cout << "Total time: " << training_duration << "s" << std::endl;
    
    // Display strategy
    MultiwayGameState display_state = base_state;
    display_state.player_cards[hero_position][0] = hero_card1;
    display_state.player_cards[hero_position][1] = hero_card2;
    
    std::vector<float> strategy = get_strategy(display_state, hero_position);
    std::vector<Action> legal = display_state.get_legal_actions();
    
    std::cout << "\n=== Strategy for " << card_to_string(hero_card1) 
              << card_to_string(hero_card2) << " ===" << std::endl;
    for (size_t i = 0; i < legal.size(); i++) {
        std::cout << std::left << std::setw(15) << action_to_string(legal[i])
                  << ": " << std::fixed << std::setprecision(1) 
                  << (strategy[i] * 100) << "%" << std::endl;
    }
}