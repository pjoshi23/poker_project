#pragma once
#include <vector>
#include <string>
#include <mutex>

struct InfosetKey {
    uint64_t h1, h2;
    bool operator==(const InfosetKey& other) const { return h1 == other.h1 && h2 == other.h2; }
};

struct InfosetKeyHash {
    std::size_t operator()(const InfosetKey& k) const {
        return k.h1 ^ (k.h2 + 0x9e3779b9 + (k.h1 << 6) + (k.h1 >> 2));
    }
};

struct InfoSet {
    std::vector<float> regret;
    std::vector<float> strategy_sum;
    std::string key_str;
    std::mutex mtx;
    InfoSet() = default;
    InfoSet(const InfoSet& o) : regret(o.regret), strategy_sum(o.strategy_sum), key_str(o.key_str) {}
};