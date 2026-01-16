#pragma once
#include <vector>
#include <cstdint>
#include <cstring>
#include <utility>

// High-performance open-addressing hash map using Robin Hood hashing
template<typename Key, typename Value, typename Hash>
class FlatHashMap {
private:
    static constexpr size_t INITIAL_CAPACITY = 1024;
    static constexpr float MAX_LOAD_FACTOR = 0.85f;
    
    struct Slot {
        Key key;
        Value value;
        uint32_t distance; // Distance from ideal position (Robin Hood)
        bool occupied;
        
        Slot() : distance(0), occupied(false) {}
    };
    
    std::vector<Slot> slots_;
    size_t size_;
    size_t capacity_;
    Hash hasher_;
    
    void resize(size_t new_capacity) {
        std::vector<Slot> old_slots = std::move(slots_);
        slots_.clear();
        slots_.resize(new_capacity);
        capacity_ = new_capacity;
        size_ = 0;
        
        for (const auto& slot : old_slots) {
            if (slot.occupied) {
                insert_internal(slot.key, slot.value);
            }
        }
    }
    
    void insert_internal(const Key& key, const Value& value) {
        if (size_ >= capacity_ * MAX_LOAD_FACTOR) {
            resize(capacity_ * 2);
        }
        
        size_t hash = hasher_(key);
        size_t pos = hash & (capacity_ - 1);
        uint32_t distance = 0;
        
        Key insert_key = key;
        Value insert_value = value;
        
        while (true) {
            Slot& slot = slots_[pos];
            
            if (!slot.occupied) {
                slot.key = insert_key;
                slot.value = insert_value;
                slot.distance = distance;
                slot.occupied = true;
                size_++;
                return;
            }
            
            // Robin Hood: steal from the rich
            if (distance > slot.distance) {
                std::swap(insert_key, slot.key);
                std::swap(insert_value, slot.value);
                std::swap(distance, slot.distance);
            }
            
            pos = (pos + 1) & (capacity_ - 1);
            distance++;
        }
    }
    
public:
    FlatHashMap() : size_(0), capacity_(INITIAL_CAPACITY) {
        slots_.resize(capacity_);
    }
    
    class iterator {
    public:
        FlatHashMap* map_;
        size_t index_;
        
        void advance() {
            while (index_ < map_->capacity_ && !map_->slots_[index_].occupied) {
                index_++;
            }
        }
        
        iterator(FlatHashMap* map, size_t index) : map_(map), index_(index) {
            advance();
        }
        
        bool operator==(const iterator& other) const {
            return index_ == other.index_;
        }
        
        bool operator!=(const iterator& other) const {
            return index_ != other.index_;
        }
        
        iterator& operator++() {
            index_++;
            advance();
            return *this;
        }
        
        // Return actual pair reference to slot data
        struct PairRef {
            const Key& first;
            Value& second;
            
            PairRef(const Key& k, Value& v) : first(k), second(v) {}
        };
        
        PairRef operator*() {
            return PairRef(map_->slots_[index_].key, map_->slots_[index_].value);
        }
        
        Slot* operator->() {
            return &map_->slots_[index_];
        }
        
        friend class FlatHashMap;
    };
    
    class const_iterator {
    private:
        const FlatHashMap* map_;
        size_t index_;
        
        void advance() {
            while (index_ < map_->capacity_ && !map_->slots_[index_].occupied) {
                index_++;
            }
        }
        
    public:
        const_iterator(const FlatHashMap* map, size_t index) : map_(map), index_(index) {
            advance();
        }
        
        bool operator==(const const_iterator& other) const {
            return index_ == other.index_;
        }
        
        bool operator!=(const const_iterator& other) const {
            return index_ != other.index_;
        }
        
        const_iterator& operator++() {
            index_++;
            advance();
            return *this;
        }
        
        struct PairRef {
            const Key& first;
            const Value& second;
            
            PairRef(const Key& k, const Value& v) : first(k), second(v) {}
        };
        
        PairRef operator*() const {
            return PairRef(map_->slots_[index_].key, map_->slots_[index_].value);
        }
    };
    
    iterator begin() { return iterator(this, 0); }
    iterator end() { return iterator(this, capacity_); }
    const_iterator begin() const { return const_iterator(this, 0); }
    const_iterator end() const { return const_iterator(this, capacity_); }
    
    Value& operator[](const Key& key) {
        size_t hash = hasher_(key);
        size_t pos = hash & (capacity_ - 1);
        uint32_t distance = 0;
        
        while (true) {
            Slot& slot = slots_[pos];
            
            if (!slot.occupied) {
                insert_internal(key, Value());
                return (*this)[key]; // Retry after insert
            }
            
            if (slot.key == key) {
                return slot.value;
            }
            
            if (distance > slot.distance) {
                insert_internal(key, Value());
                return (*this)[key];
            }
            
            pos = (pos + 1) & (capacity_ - 1);
            distance++;
        }
    }
    
    iterator find(const Key& key) {
        size_t hash = hasher_(key);
        size_t pos = hash & (capacity_ - 1);
        uint32_t distance = 0;
        
        while (true) {
            Slot& slot = slots_[pos];
            
            if (!slot.occupied) {
                return end();
            }
            
            if (slot.key == key) {
                return iterator(this, pos);
            }
            
            if (distance > slot.distance) {
                return end();
            }
            
            pos = (pos + 1) & (capacity_ - 1);
            distance++;
        }
    }
    
    const_iterator find(const Key& key) const {
        size_t hash = hasher_(key);
        size_t pos = hash & (capacity_ - 1);
        uint32_t distance = 0;
        
        while (true) {
            const Slot& slot = slots_[pos];
            
            if (!slot.occupied) {
                return end();
            }
            
            if (slot.key == key) {
                return const_iterator(this, pos);
            }
            
            if (distance > slot.distance) {
                return end();
            }
            
            pos = (pos + 1) & (capacity_ - 1);
            distance++;
        }
    }
    
    iterator erase(iterator it) {
        size_t pos = it.index_;
        slots_[pos].occupied = false;
        size_--;
        
        // Backward shift to maintain Robin Hood invariant
        size_t next_pos = (pos + 1) & (capacity_ - 1);
        while (slots_[next_pos].occupied && slots_[next_pos].distance > 0) {
            slots_[pos] = slots_[next_pos];
            slots_[pos].distance--;
            slots_[next_pos].occupied = false;
            pos = next_pos;
            next_pos = (pos + 1) & (capacity_ - 1);
        }
        
        return iterator(this, pos);
    }
    
    size_t size() const { return size_; }
    bool empty() const { return size_== 0; }
};