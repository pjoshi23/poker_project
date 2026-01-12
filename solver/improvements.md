# No-Limit Hold'em MCCFR Solver: Improvement Roadmap

This document outlines improvements to transform the current basic MCCFR solver into a production-quality poker solver.

---

## 1. Programming Optimizations

### 1.1 Multi-threading
**Current State**: Single-threaded
**Improvement**: Parallelize training iterations

```cpp
// Each thread trains independently with its own RNG
#pragma omp parallel for
for (int i = 0; i < iterations; i++) {
    GameState iter_state = base_state;
    // Deal cards, run MCCFR
    mccfr(iter_state, hero_position);
}
```

**Benefits**:
- 4-8x speedup on modern CPUs
- Linear scaling with core count for embarrassingly parallel MCCFR iterations

**Implementation Notes**:
- Use thread-local RNG (already have this structure)
- Protect infoset map with mutex or use lock-free data structures
- Consider thread-local infoset maps merged periodically

---

### 1.2 Memory Optimization

**Current Issue**: Each InfoSet stores full float vectors
**Improvements**:

1. **Compressed Regret Storage**
   ```cpp
   // Store regrets as int16_t with scaling factor
   struct CompactInfoSet {
       std::vector<int16_t> regret;  // -32768 to 32767
       std::vector<int16_t> strategy_sum;
       float scale_factor = 1.0f;
   };
   ```
   - 4x memory reduction
   - Minimal accuracy loss

2. **Regret Pruning**
   - Don't create infosets for rarely-visited states
   - Remove infosets with near-zero regrets periodically
   - Threshold: Only keep infosets visited >10 times

3. **Custom Allocator**
   ```cpp
   // Pool allocator for InfoSets
   class InfoSetPool {
       std::vector<std::unique_ptr<char[]>> chunks;
       // Fast allocation without fragmentation
   };
   ```

**Expected Benefit**: 3-5x memory reduction, allowing deeper trees

---

### 1.3 Faster Infoset Lookups

**Current**: std::unordered_map with hash collisions
**Improvements**:

1. **Perfect Hashing**
   - Pre-compute hash table size
   - Minimize collisions with better hash function

2. **Flat Hash Map**
   ```cpp
   #include <absl/container/flat_hash_map.h>
   absl::flat_hash_map<InfosetKey, InfoSet*> infosets;
   ```
   - 2-3x faster lookups than std::unordered_map

3. **Cache-Friendly Layout**
   - Store frequently-accessed infosets contiguously
   - Use struct-of-arrays instead of array-of-structs

**Expected Benefit**: 20-40% speedup in overall runtime

---

### 1.4 SIMD Optimizations

**Target**: Regret matching and strategy calculations

```cpp
// Vectorized regret matching
#include <immintrin.h>

void regret_match_simd(const float* regrets, float* strategy, int n) {
    __m256 sum = _mm256_setzero_ps();
    __m256 zero = _mm256_setzero_ps();
    
    for (int i = 0; i < n; i += 8) {
        __m256 r = _mm256_load_ps(&regrets[i]);
        __m256 pos_r = _mm256_max_ps(r, zero);
        sum = _mm256_add_ps(sum, pos_r);
    }
    // Normalize...
}
```

**Expected Benefit**: 15-25% speedup for regret matching operations

---

### 1.5 State Representation Optimization

**Current**: Copying entire GameState structs
**Improvement**: Use immutable state with copy-on-write

```cpp
struct GameStateView {
    const GameState* parent;
    Action last_action;
    
    // Compute derived fields on-demand
    float get_pot() const;
    int get_acting_player() const;
};
```

**Benefits**:
- Reduce memory copies
- Better cache locality
- Faster state transitions

---

## 2. Algorithmic Improvements

### 2.1 Hand Bucketing / Card Abstraction

**Current Issue**: Each hand combination creates separate infosets (1326 preflop combos)
**Solution**: Group similar hands together

#### Preflop Abstraction
```cpp
enum class PreflopBucket {
    PREMIUM,      // AA, KK, QQ, AKs
    STRONG,       // JJ, TT, AQs, AKo
    MEDIUM,       // 99-77, AJs, AQo, KQs
    WEAK,         // Low pairs, suited connectors
    TRASH         // Everything else
};

int get_preflop_bucket(int c1, int c2) {
    // Map 1326 combos -> 5-10 buckets
}
```

#### Postflop Abstraction
**Methods**:

1. **Hand Strength Bucketing**
   ```cpp
   float hand_strength = compute_equity(my_cards, board);
   int bucket = (int)(hand_strength * NUM_BUCKETS);
   ```

2. **Earth Mover's Distance (EMD)**
   - Cluster hands by equity distribution against opponent range
   - Industry standard for high-quality abstractions

3. **K-means Clustering**
   ```cpp
   // Cluster hands by [equity, potential, position]
   std::vector<float> features = {
       current_equity,
       equity_if_improve,
       equity_if_opponent_improves,
       num_outs
   };
   int bucket = kmeans_predict(features);
   ```

**Expected Benefit**: 10-100x fewer infosets, 10-50x faster training

---

### 2.2 Action Abstraction

**Current**: 9 actions per decision (too many)
**Better Abstractions**:

#### Dynamic Action Abstraction
```cpp
std::vector<Action> get_abstract_actions(const GameState& state) {
    std::vector<Action> actions;
    
    // Always have fold/check/call
    if (facing_bet) actions.push_back(FOLD);
    actions.push_back(CHECK_CALL);
    
    // Context-dependent bet sizes
    if (state.betting_round == 0) {
        // Preflop: 2.5x, 3x only
        actions.push_back(BET_POT);  // ~3x
    } else if (state.pot / state.my_stack > 0.5) {
        // Short SPR: all-in focused
        actions.push_back(ALL_IN);
    } else {
        // Normal SPR: 33%, 75%, pot
        actions.push_back(BET_33);
        actions.push_back(BET_75);
        actions.push_back(BET_POT);
    }
    
    return actions;
}
```

**Benefits**:
- Fewer actions = faster training
- More realistic bet sizing
- Better convergence

---

### 2.3 CFR Variants

**Current**: Vanilla MCCFR (External Sampling)
**Better Algorithms**:

#### CFR+ (Regret Matching+)
```cpp
// Reset negative regrets to 0 periodically
if (iteration % 1000 == 0) {
    for (auto& [key, infoset] : infosets) {
        for (float& r : infoset.regret) {
            r = std::max(0.0f, r);
        }
    }
}
```
- **Benefit**: Faster convergence (2-3x)

#### Linear CFR
```cpp
// Weight recent iterations more heavily
float iteration_weight = iteration + 1;
infoset.regret[i] += regret * iteration_weight;
infoset.strategy_sum[i] += strategy[i] * iteration_weight;
```
- **Benefit**: Better late-stage convergence

#### Discounted CFR
```cpp
const float DISCOUNT_ALPHA = 1.5;
const float DISCOUNT_BETA = 0.5;

if (iteration > DISCOUNT_THRESHOLD) {
    float discount = pow(iteration / DISCOUNT_THRESHOLD, DISCOUNT_ALPHA);
    for (float& r : infoset.regret) r /= discount;
    
    discount = pow(iteration / DISCOUNT_THRESHOLD, DISCOUNT_BETA);
    for (float& s : infoset.strategy_sum) s /= discount;
}
```
- **Benefit**: Forget early bad strategies, 5-10x faster convergence

---

### 2.4 Outcome Sampling

**Current**: External Sampling (sample opponent actions)
**Alternative**: Outcome Sampling (sample all players)

```cpp
float mccfr_outcome_sampling(GameState state, float prob) {
    if (state.is_terminal()) return calculate_payoff(state);
    
    // Sample ALL players' actions
    std::vector<Action> legal = state.get_legal_actions();
    std::vector<float> strategy = regret_match(infoset);
    
    int action_idx = sample_from_distribution(strategy);
    float action_prob = strategy[action_idx];
    
    GameState next = apply_action(state, legal[action_idx]);
    float utility = mccfr_outcome_sampling(next, prob * action_prob);
    
    // Update with importance sampling
    float sampled_utility = utility / action_prob;
    // ... update regrets
}
```

**Benefits**:
- Lower variance than External Sampling
- Better for deep trees
- Used by Libratus (CMU's poker AI)

---

### 2.5 Blueprint + Subgame Refinement

**Concept**: Solve coarse abstraction first, then refine

```cpp
// Phase 1: Train coarse blueprint (5 buckets, 3 actions)
train_blueprint(5_buckets, 3_actions, 1M_iterations);

// Phase 2: Refine in real-time during play
void refine_subgame(GameState state) {
    // Use fine abstraction (50 buckets, 9 actions)
    // Train for 10K iterations from this state
    // Use blueprint strategy as warm start
}
```

**Benefits**:
- Fast initial training
- High precision where it matters
- Used by Libratus and Pluribus

---

## 3. Game Theory Improvements

### 3.1 Exploitability Calculation

**Add metric to measure strategy quality**:

```cpp
float calculate_exploitability(const Strategy& strategy) {
    // Compute best response against current strategy
    float br_value = compute_best_response(strategy);
    float nash_value = compute_nash_equilibrium_value();
    return br_value - nash_value;
}
```

**Use Cases**:
- Know when to stop training
- Compare different abstractions
- Validate solver correctness

---

### 3.2 Range-Based Training

**Current**: Train one hand at a time
**Better**: Train full ranges

```cpp
struct Range {
    std::array<float, 1326> weights;  // Weight for each combo
};

void train_range(const Range& hero_range, int iterations) {
    for (int i = 0; i < iterations; i++) {
        // Sample hand from range
        int combo = sample_from_range(hero_range);
        int c1 = combo_to_cards[combo][0];
        int c2 = combo_to_cards[combo][1];
        
        // Train this combo
        solve_situation(c1, c2, ...);
    }
}
```

**Benefits**:
- More realistic opponent modeling
- Better convergence to Nash equilibrium
- Can implement GTO strategies

---

### 3.3 Multi-Street Planning

**Current**: Treats each street independently
**Better**: Plan ahead for future streets

```cpp
struct StreetPlan {
    std::vector<Action> flop_actions;
    std::map<int, std::vector<Action>> turn_actions;  // By turn card
    std::map<int, std::vector<Action>> river_actions;
};

StreetPlan plan_streets(GameState state) {
    // Consider future streets when choosing current action
    // "If I bet 75% here, what's my plan on scary turn cards?"
}
```

---

## 4. Infrastructure Improvements

### 4.1 Strategy Saving/Loading

```cpp
class StrategySerializer {
public:
    void save(const std::string& filename) {
        std::ofstream file(filename, std::ios::binary);
        
        // Write header
        uint64_t num_infosets = infosets.size();
        file.write((char*)&num_infosets, sizeof(num_infosets));
        
        // Write each infoset
        for (const auto& [key, infoset] : infosets) {
            file.write((char*)&key, sizeof(key));
            // Serialize infoset...
        }
    }
    
    void load(const std::string& filename) {
        // Reconstruct infoset map
    }
};
```

**Benefits**:
- Train once, use forever
- Share strategies across runs
- Incremental training

---

### 4.2 Checkpoint System

```cpp
void save_checkpoint(int iteration) {
    if (iteration % CHECKPOINT_INTERVAL == 0) {
        save_strategy("checkpoint_" + std::to_string(iteration) + ".dat");
        save_metadata(iteration, exploitability, time_elapsed);
    }
}
```

---

### 4.3 Web Interface

**Build a visualization tool**:

```javascript
// Show strategy as a heat map
function displayStrategy(situation, strategy) {
    // Visual representation of:
    // - Hand range
    // - Action frequencies
    // - EV calculations
    // - Equity graphs
}
```

**Features**:
- Interactive hand input
- Board texture analysis
- Range viewer
- Action advisor

---

### 4.4 Validation Suite

```cpp
void run_validation_tests() {
    // Test 1: Dominated actions should have 0% frequency
    assert(strategy["72o"]["preflop_raise"] < 0.01);
    
    // Test 2: Strong hands should raise
    assert(strategy["AA"]["preflop_raise"] > 0.95);
    
    // Test 3: Nash equilibrium properties
    assert(exploitability < THRESHOLD);
    
    // Test 4: Bet sizing consistency
    assert(total_bet_frequency == 1.0);
}
```

---

## 5. Advanced Features

### 5.1 Opponent Modeling

**Exploit non-GTO opponents**:

```cpp
struct OpponentModel {
    float aggression_factor;
    float vpip;  // Voluntarily put $ in pot
    float pfr;   // Preflop raise
    
    // Adjust strategy against this opponent
    Strategy get_exploitative_strategy(const GameState& state);
};
```

---

### 5.2 ICM / Tournament Considerations

**Current**: Chip EV only
**Add**: Independent Chip Model for tournaments

```cpp
float calculate_icm_ev(const GameState& state, 
                       const std::vector<float>& payouts) {
    // Account for bubble pressure
    // Stack preservation in tournaments
    // Final table dynamics
}
```

---

### 5.3 Multi-Way Pots

**Current**: Heads-up only
**Extend**: 3+ players

```cpp
struct MultiWayState {
    std::vector<Player> players;
    std::vector<bool> active;  // Who's still in the hand
    
    float mccfr_multiway(int training_player);
};
```

**Challenges**:
- Exponentially more complex
- Multiple opponents to model
- Coalition dynamics

---

### 5.4 Real-Time Solver

**Use during actual play**:

```cpp
class RealTimeSolver {
    std::chrono::milliseconds time_limit;
    
    Strategy solve_with_time_limit(GameState state) {
        auto start = std::chrono::now();
        
        while (elapsed() < time_limit) {
            run_iteration();
            
            if (converged()) break;
        }
        
        return get_current_strategy();
    }
};
```

---

## 6. Priority Ranking

### Immediate (1-2 weeks):
1. ✅ Multi-threading (4-8x speedup)
2. ✅ CFR+ algorithm (2-3x faster convergence)
3. ✅ Basic hand bucketing (10x memory reduction)
4. ✅ Strategy save/load

### Short-term (1 month):
5. ✅ Action abstraction
6. ✅ Better card abstraction (EMD/clustering)
7. ✅ Exploitability calculation
8. ✅ Memory optimization

### Medium-term (2-3 months):
9. ✅ Discounted CFR
10. ✅ Blueprint + refinement
11. ✅ Web interface
12. ✅ Validation suite

### Long-term (3-6 months):
13. ✅ Outcome sampling
14. ✅ Multi-way pots
15. ✅ Opponent modeling
16. ✅ Real-time solver

---

## 7. Performance Targets

| Metric | Current | Target | Improvement |
|--------|---------|--------|-------------|
| Iterations/sec | ~100 | ~10,000 | 100x |
| Memory/infoset | 80 bytes | 10 bytes | 8x |
| Convergence time | 100k iters | 10k iters | 10x |
| Exploitability | Unknown | <1% pot | Measurable |
| Abstraction size | 1326 hands | 50 buckets | 26x |

---

## 8. Code Quality

### 8.1 Testing
```cpp
TEST(MCCFRTest, TerminalNodesReturnCorrectPayoff) {
    GameState state = create_fold_state();
    EXPECT_EQ(calculate_payoff(state), expected_value);
}

TEST(MCCFRTest, StrategyConvergesToNash) {
    train(simple_game, 1000000);
    EXPECT_LT(calculate_exploitability(), 0.01);
}
```

### 8.2 Documentation
- Doxygen comments
- Algorithm explanations
- Example usage
- Performance benchmarks

### 8.3 Profiling
```bash
# Find bottlenecks
perf record ./nlh_solver ...
perf report

# Memory profiling
valgrind --tool=massif ./nlh_solver ...
```

---

## Summary

The current solver is a **solid foundation**. With these improvements, you can build a **production-quality** poker solver competitive with commercial solvers like PioSOLVER and GTO+.

**Recommended path**:
1. Start with multi-threading + CFR+ (easy wins)
2. Add hand bucketing (essential for scaling)
3. Implement save/load (practical necessity)
4. Build validation suite (measure progress)
5. Iterate on abstractions and algorithms

The goal is to go from solving toy examples in minutes to solving real poker spots in seconds with near-optimal strategies.