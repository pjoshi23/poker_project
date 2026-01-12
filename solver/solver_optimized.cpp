#include "solver_optimized.h"
#include "evaluator.h"
#include <iostream>
#include <iomanip>
#include <cmath>
#include <algorithm>
#include <chrono>
#include <signal.h>
#include <cstring>

// Global flag for signal handling
volatile sig_atomic_t g_interrupted = 0;

void signal_handler(int signum) {
    std::cerr << "\n Caught signal " << signum << " (" << strsignal(signum) << ")" << std::endl;
    g_interrupted = 1;
}

void OptimizedMCCFRSolver::MemoryStats::print() const {
    std::cout << "\n=== Memory Statistics ===" << std::endl;
    std::cout << "Total Infosets: " << total_infosets << std::endl;
    std::cout << "Pool Memory: " << (pool_memory_bytes / 1024.0 / 1024.0) 
              << " MB" << std::endl;
    std::cout << "Allocated: " << (allocated_bytes / 1024.0 / 1024.0) 
              << " MB" << std::endl;
    std::cout << "Pruned Infosets: " << pruned_count << std::endl;
    
    if (total_infosets > 0) {
        float avg_bytes = static_cast<float>(allocated_bytes) / total_infosets;
        std::cout << "Avg bytes/infoset: " << avg_bytes << std::endl;
    }
}

OptimizedMCCFRSolver::MemoryStats OptimizedMCCFRSolver::get_memory_stats() const {
    MemoryStats stats;
    stats.total_infosets = infosets_.size();
    stats.pool_memory_bytes = pool_.get_memory_usage();
    stats.allocated_bytes = pool_.get_allocated_bytes();
    stats.pruned_count = pruned_count_;
    return stats;
}

void OptimizedMCCFRSolver::prune_infosets() {
    size_t before = infosets_.size();
    
    auto it = infosets_.begin();
    while (it != infosets_.end()) {
        if (!it->second.should_keep(MIN_VISIT_COUNT, REGRET_PRUNE_THRESHOLD)) {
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

CompactInfoSet& OptimizedMCCFRSolver::get_or_create_infoset(
    const InfosetKey& key, int num_actions) {
    
    auto it = infosets_.find(key);
    if (it != infosets_.end()) {
        return it->second;
    }
    
    size_t needed = CompactInfoSet::memory_size(num_actions);
    void* mem = pool_.allocate(needed);
    
    CompactInfoSet new_infoset;
    new_infoset.init(num_actions, mem);
    
    infosets_[key] = new_infoset;
    return infosets_[key];
}

void OptimizedMCCFRSolver::merge(const OptimizedMCCFRSolver& other) {
    std::cout << "  [MERGE] Merging " << other.infosets_.size() << " infosets..." << std::endl;
    
    size_t merged = 0;
    size_t created = 0;
    
    for (const auto& pair : other.infosets_) {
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

InfosetKey OptimizedMCCFRSolver::get_infoset_key(const GameState& state, int player) {
    uint64_t cards_hash = 14695981039346656037ULL;
    
    auto mix = [](uint64_t& h, uint64_t v) {
        h = (h ^ v) * 1099511628211ULL;
    };
    
    mix(cards_hash, state.betting_round);
    
    int c1 = (player == 0) ? state.p0_card1 : state.p1_card1;
    int c2 = (player == 0) ? state.p0_card2 : state.p1_card2;
    if (c1 > c2) std::swap(c1, c2);
    mix(cards_hash, c1);
    mix(cards_hash, c2);
    
    for (int i = 0; i < state.board_count; i++) {
        mix(cards_hash, state.board[i]);
    }
    
    uint64_t hist_hash = 14695981039346656037ULL;
    for (int i = 0; i < state.history_count; i++) {
        mix(hist_hash, state.history[i]);
    }
    
    return {cards_hash, hist_hash};
}

std::vector<float> OptimizedMCCFRSolver::regret_match(const CompactInfoSet& infoset) {
    int n = infoset.num_actions;
    std::vector<float> strategy(n);
    
    float sum_positive = 0;
    for (int i = 0; i < n; i++) {
        float r = infoset.get_regret(i);
        sum_positive += std::max(0.0f, r);
    }
    
    if (sum_positive > 0) {
        for (int i = 0; i < n; i++) {
            strategy[i] = std::max(0.0f, infoset.get_regret(i)) / sum_positive;
        }
    } else {
        for (int i = 0; i < n; i++) {
            strategy[i] = 1.0f / n;
        }
    }
    
    return strategy;
}

int OptimizedMCCFRSolver::deal_random_card(const std::vector<bool>& used) {
    std::vector<int> available;
    for (int c = 0; c < DECK_SIZE; c++) {
        if (!used[c]) available.push_back(c);
    }
    
    if (available.empty()) return -1;
    
    int idx = rng.uniform_int(0, available.size() - 1);
    return available[idx];
}

float OptimizedMCCFRSolver::calculate_payoff(const GameState& state) {
    if (state.history_count > 0 && state.history[state.history_count - 1] == 'F') {
        int folder = state.acting_player;
        if (folder == 0) {
            return -(STARTING_STACK - state.p0_stack);
        } else {
            return (STARTING_STACK - state.p1_stack);
        }
    }
    
    int p0_score = evaluate_hand(state.p0_card1, state.p0_card2, state.board, state.board_count);
    int p1_score = evaluate_hand(state.p1_card1, state.p1_card2, state.board, state.board_count);
    
    if (p0_score > p1_score) {
        return (STARTING_STACK - state.p1_stack);
    } else if (p1_score > p0_score) {
        return -(STARTING_STACK - state.p0_stack);
    } else {
        return 0.0f;
    }
}

float OptimizedMCCFRSolver::mccfr(GameState state, int training_player, int iteration_weight) {
    if (state.is_terminal()) {
        float payoff = calculate_payoff(state);
        return (training_player == 0) ? payoff : -payoff;
    }
    
    if (state.is_chance_node()) {
        std::vector<bool> used(DECK_SIZE, false);
        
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
        
        int cards_to_deal = 0;
        if (state.betting_round == 1 && state.board_count == 0) {
            cards_to_deal = 3;
        } else if (state.betting_round == 2 && state.board_count == 3) {
            cards_to_deal = 1;
        } else if (state.betting_round == 3 && state.board_count == 4) {
            cards_to_deal = 1;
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
        state.acting_player = 0;
        
        return mccfr(state, training_player, iteration_weight);
    }
    
    int acting_player = state.acting_player;
    std::vector<Action> legal_actions = state.get_legal_actions();
    
    if (legal_actions.empty()) {
        if (state.betting_round >= 4 || (state.betting_round == 3 && state.board_count == 5)) {
            float payoff = calculate_payoff(state);
            return (training_player == 0) ? payoff : -payoff;
        }
        
        GameState next_state = state;
        next_state.betting_round++;
        next_state.p0_invested_this_round = 0;
        next_state.p1_invested_this_round = 0;
        next_state.acting_player = 0;
        
        return mccfr(next_state, training_player, iteration_weight);
    }
    
    InfosetKey key = get_infoset_key(state, acting_player);
    CompactInfoSet& infoset = get_or_create_infoset(key, legal_actions.size());
    infoset.increment_visits();
    
    std::vector<float> strategy = regret_match(infoset);
    
    if (acting_player == training_player) {
        for (size_t i = 0; i < strategy.size(); i++) {
            infoset.add_strategy_sum(i, strategy[i] * iteration_weight);
        }
        
        std::vector<float> action_values(legal_actions.size());
        float node_value = 0;
        
        for (size_t i = 0; i < legal_actions.size(); i++) {
            GameState next_state = apply_action(state, legal_actions[i]);
            action_values[i] = mccfr(next_state, training_player, iteration_weight);
            node_value += strategy[i] * action_values[i];
        }
        
        for (size_t i = 0; i < legal_actions.size(); i++) {
            float regret = action_values[i] - node_value;
            infoset.add_regret(i, regret);
        }
        
        return node_value;
    } else {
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

std::vector<float> OptimizedMCCFRSolver::get_strategy(const GameState& state, int player) {
    InfosetKey key = get_infoset_key(state, player);
    
    if (infosets_.find(key) == infosets_.end()) {
        std::vector<Action> legal = state.get_legal_actions();
        return std::vector<float>(legal.size(), 1.0f / legal.size());
    }
    
    const CompactInfoSet& infoset = infosets_[key];
    std::vector<float> strategy(infoset.num_actions);
    
    float sum = 0;
    for (int i = 0; i < infoset.num_actions; i++) {
        sum += infoset.get_strategy_sum(i);
    }
    
    if (sum > 0) {
        for (int i = 0; i < infoset.num_actions; i++) {
            strategy[i] = infoset.get_strategy_sum(i) / sum;
        }
    } else {
        for (int i = 0; i < infoset.num_actions; i++) {
            strategy[i] = 1.0f / infoset.num_actions;
        }
    }
    
    return strategy;
}

void OptimizedMCCFRSolver::solve_situation(int hero_card1, int hero_card2, int hero_position,
                                           const std::vector<int>& board, const std::string& history,
                                           int iterations) {
    std::cout << "[INIT] Starting solve_situation..." << std::endl;
    std::cout << "[INIT] Hero cards: " << card_to_string(hero_card1) << card_to_string(hero_card2) << std::endl;
    std::cout << "[INIT] Position: " << hero_position << std::endl;
    std::cout << "[INIT] Iterations: " << iterations << std::endl;
    
    int aggression_score = 0;
    for (char c : history) {
        if (c == 'P' || c == 'o' || c == 's' || c == 'h' || c == 't' || c == 'q' || c == 'A') 
            aggression_score++;
    }
    
    float percentile = 0.80f;
    if (aggression_score >= 1) percentile = 0.30f;
    if (aggression_score >= 2) percentile = 0.15f;
    if (aggression_score >= 3) percentile = 0.08f;
    
    std::cout << "[RANGES] Heuristic: Detected aggression score " << aggression_score 
              << ", assigning Top " << (int)(percentile*100) << "% ranges." << std::endl;

    std::cout << "[RANGES] Creating hero range..." << std::endl;
    Range hero_range = Range::top_percent(percentile);
    std::cout << "[RANGES] Creating villain range..." << std::endl;
    Range villain_range = Range::top_percent(percentile);
    
    if (!board.empty() && aggression_score >= 1) {
        std::cout << "[RANGES] Filtering ranges by board strength..." << std::endl;
        hero_range.filter_by_strength(board, SCORE_PAIR, 0.1f);
        villain_range.filter_by_strength(board, SCORE_PAIR, 0.1f);
        std::cout << "[RANGES] Filtered for Pair+ (10% bluffs)" << std::endl;
    }
    
    std::cout << "[RANGES] Setting hero hand weight..." << std::endl;
    hero_range.set_weight(hero_card1, hero_card2, 1.0f);
    
    std::cout << "[SOLVE] Calling solve_with_ranges..." << std::endl;
    solve_with_ranges(hero_position, board, history, iterations, 
                     hero_range, villain_range, hero_card1, hero_card2);
}

void OptimizedMCCFRSolver::solve_with_ranges(int hero_position, const std::vector<int>& board, 
                                             const std::string& history, int iterations,
                                             const Range& hero_range, const Range& villain_range,
                                             int target_h1, int target_h2) {
    // Setup signal handlers
    signal(SIGTERM, signal_handler);
    signal(SIGINT, signal_handler);
    signal(SIGSEGV, signal_handler);
    signal(SIGABRT, signal_handler);
    
    std::cout << "\n=== Memory-Optimized Solver ===" << std::endl;
    std::cout << "Using compressed int16_t storage (4x memory reduction)" << std::endl;
    std::cout << "Pruning threshold: " << MIN_VISIT_COUNT << " visits, " 
              << REGRET_PRUNE_THRESHOLD << " regret" << std::endl;
    std::cout << std::endl;
    
    std::cout << "[STATE] Building base state..." << std::endl;
    GameState base_state;
    base_state.pot = BLIND_SB + BLIND_BB;
    base_state.p0_stack = STARTING_STACK - BLIND_SB;
    base_state.p1_stack = STARTING_STACK - BLIND_BB;
    base_state.p0_invested_this_round = BLIND_SB;
    base_state.p1_invested_this_round = BLIND_BB;
    base_state.betting_round = 0;
    base_state.acting_player = 0;
    
    std::cout << "[HISTORY] Parsing action history..." << std::endl;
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
    std::cout << "[HISTORY] Found " << rounds.size() << " betting rounds in history" << std::endl;
    
    for (size_t round_idx = 0; round_idx < rounds.size(); round_idx++) {
        const std::string& round_actions = rounds[round_idx];
        std::cout << "[HISTORY] Round " << round_idx << ": " << round_actions << std::endl;
        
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
    
    std::cout << "[BOARD] Adding board cards..." << std::endl;
    for (int card : board) {
        base_state.add_board(card);
        std::cout << "[BOARD] Added: " << card_to_string(card) << std::endl;
    }
    
    if (board.size() >= 3 && base_state.betting_round < 1) base_state.betting_round = 1;
    if (board.size() >= 4 && base_state.betting_round < 2) base_state.betting_round = 2;
    if (board.size() >= 5 && base_state.betting_round < 3) base_state.betting_round = 3;
    
    std::cout << "[STATE] Final betting round: " << base_state.betting_round << std::endl;
    std::cout << "[STATE] Pot: " << base_state.pot << std::endl;
    
    int num_threads = std::thread::hardware_concurrency();
    if (num_threads == 0) num_threads = 4;
    if (iterations < 1000) num_threads = 1;
    
    std::cout << "\n[THREADS] Detected " << std::thread::hardware_concurrency() << " hardware threads" << std::endl;
    std::cout << "[THREADS] Using " << num_threads << " threads for training" << std::endl;
    std::cout << "[THREADS] Iterations per thread: " << (iterations / num_threads) << std::endl;
    
    std::vector<std::thread> threads;
    std::vector<OptimizedMCCFRSolver> thread_solvers(num_threads);
    
    int iters_per_thread = iterations / num_threads;
    
    std::cout << "\n[TRAINING] Starting training threads..." << std::endl;
    auto training_start = std::chrono::high_resolution_clock::now();
    
    auto thread_task = [&](int thread_id, int my_iters) {
        std::cout << "[THREAD-" << thread_id << "] Started with " << my_iters << " iterations" << std::endl;
        
        SimpleRNG my_rng(thread_id + 12345);
        int report_interval = std::max(1, my_iters / 20);
        
        try {
            for (int i = 0; i < my_iters; i++) {
                if (g_interrupted) {
                    std::cerr << "[THREAD-" << thread_id << "] Interrupted at iteration " << i << std::endl;
                    break;
                }
                
                if (thread_id == 0 && i % report_interval == 0 && i > 0) {
                    auto now = std::chrono::high_resolution_clock::now();
                    auto elapsed = std::chrono::duration_cast<std::chrono::seconds>(now - training_start).count();
                    float progress = (float)i / my_iters * 100.0f;
                    float its_per_sec = (float)i / std::max(1.0, (double)elapsed);
                    
                    std::cout << "[PROGRESS] " << std::fixed << std::setprecision(1) 
                              << progress << "% (" << i << "/" << my_iters << ") "
                              << "- " << (int)its_per_sec << " it/s "
                              << "- Infosets: " << thread_solvers[thread_id].infosets_.size()
                              << " - Elapsed: " << elapsed << "s" << std::endl;
                }
                
                if (i > 0 && i % PRUNE_INTERVAL == 0 && thread_id == 0) {
                    std::cout << "[PRUNE] Iteration " << i << " - Running pruning..." << std::endl;
                    thread_solvers[thread_id].prune_infosets();
                }
                
                std::vector<bool> dead_cards(52, false);
                for (int c : board) dead_cards[c] = true;
                
                std::pair<int, int> hero_hand = hero_range.sample(my_rng, dead_cards);
                if (hero_hand.first == -1) {
                    if (i < 10) {
                        std::cerr << "[THREAD-" << thread_id << "] WARNING: Failed to sample hero hand at iteration " << i << std::endl;
                    }
                    continue;
                }
                
                dead_cards[hero_hand.first] = true;
                dead_cards[hero_hand.second] = true;
                
                std::pair<int, int> villain_hand = villain_range.sample(my_rng, dead_cards);
                if (villain_hand.first == -1) {
                    if (i < 10) {
                        std::cerr << "[THREAD-" << thread_id << "] WARNING: Failed to sample villain hand at iteration " << i << std::endl;
                    }
                    continue;
                }
                
                GameState iter_state = base_state;
                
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
                
                int iter_weight = std::max(1, i);
                thread_solvers[thread_id].mccfr(iter_state, i % 2, iter_weight);
            }
            
            std::cout << "[THREAD-" << thread_id << "] Completed successfully" << std::endl;
            
        } catch (const std::exception& e) {
            std::cerr << "[THREAD-" << thread_id << "] ❌ EXCEPTION: " << e.what() << std::endl;
        } catch (...) {
            std::cerr << "[THREAD-" << thread_id << "] ❌ UNKNOWN EXCEPTION" << std::endl;
        }
    };
    
    for (int t = 0; t < num_threads; t++) {
        threads.emplace_back(thread_task, t, iters_per_thread);
    }
    
    std::cout << "[TRAINING] All threads launched, waiting for completion..." << std::endl;
    
    for (int t = 0; t < num_threads; t++) {
        if (threads[t].joinable()) {
            std::cout << "[TRAINING] Joining thread " << t << "..." << std::endl;
            threads[t].join();
            std::cout << "[TRAINING] Thread " << t << " joined" << std::endl;
        }
    }
    
    auto training_end = std::chrono::high_resolution_clock::now();
    auto training_duration = std::chrono::duration_cast<std::chrono::seconds>(training_end - training_start).count();
    
    std::cout << "\n[TRAINING] All threads completed in " << training_duration << " seconds" << std::endl;
    std::cout << "[MERGE] Merging " << num_threads << " thread results..." << std::endl;
    
    for (int t = 0; t < num_threads; t++) {
        std::cout << "[MERGE] Merging thread " << t << " (" << thread_solvers[t].infosets_.size() << " infosets)..." << std::endl;
        this->merge(thread_solvers[t]);
    }
    
    std::cout << "[MERGE] Merge complete" << std::endl;
    
    std::cout << "\n[PRUNE] Final pruning..." << std::endl;
    prune_infosets();
    
    auto stats = get_memory_stats();
    stats.print();
    
    std::cout << "\n✅ Training complete! Total infosets: " << infosets_.size() << std::endl;
    std::cout << "Total training time: " << training_duration << " seconds" << std::endl;
    std::cout << "Iterations per second: " << (iterations / std::max(1.0, (double)training_duration)) << std::endl;
    
    if (target_h1 != -1) {
        std::cout << "\n[STRATEGY] Computing strategy for target hand..." << std::endl;
        GameState display_state = base_state;
        if (hero_position == 0) {
            display_state.p0_card1 = target_h1;
            display_state.p0_card2 = target_h2;
        } else {
            display_state.p1_card1 = target_h1;
            display_state.p1_card2 = target_h2;
        }
        
        if (display_state.is_chance_node()) {
            std::cout << "[STRATEGY] Handling chance node..." << std::endl;
            std::vector<bool> used(DECK_SIZE, false);
            used[target_h1] = true;
            used[target_h2] = true;
            for(int c : board) used[c] = true;
            
            int o1 = deal_random_card(used);
            used[o1] = true;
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
        
        std::cout << "\n=== Strategy for " << card_to_string(target_h1) 
                  << card_to_string(target_h2) << " ===" << std::endl;
        for (size_t i = 0; i < legal.size(); i++) {
            std::cout << std::left << std::setw(15) << action_to_string(legal[i])
                      << ": " << std::fixed << std::setprecision(1) 
                      << (strategy[i] * 100) << "%" << std::endl;
        }
    }
    
    std::cout << "\n[COMPLETE] solve_with_ranges finished successfully" << std::endl;
}