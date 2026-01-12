#pragma once
#include <vector>
#include <memory>
#include <cstdint>
#include <cstring>

// Pool allocator for efficient InfoSet allocation
class InfoSetPool {
public:
    static constexpr size_t CHUNK_SIZE = 1024 * 1024; // 1MB chunks
    static constexpr size_t ALIGNMENT = 16;
    
    InfoSetPool() : current_chunk_(nullptr), chunk_offset_(0) {
        allocate_new_chunk();
    }
    
    // Allocate memory from pool
    void* allocate(size_t size) {
        // Align size
        size = (size + ALIGNMENT - 1) & ~(ALIGNMENT - 1);
        
        // Check if current chunk has space
        if (chunk_offset_ + size > CHUNK_SIZE) {
            allocate_new_chunk();
        }
        
        void* ptr = current_chunk_ + chunk_offset_;
        chunk_offset_ += size;
        total_allocated_ += size;
        
        return ptr;
    }
    
    // Get total memory usage
    size_t get_memory_usage() const {
        return chunks_.size() * CHUNK_SIZE;
    }
    
    size_t get_allocated_bytes() const {
        return total_allocated_;
    }
    
    // Clear all allocations (for testing/benchmarking)
    void clear() {
        chunks_.clear();
        current_chunk_ = nullptr;
        chunk_offset_ = 0;
        total_allocated_ = 0;
        allocate_new_chunk();
    }
    
private:
    void allocate_new_chunk() {
        chunks_.emplace_back(new char[CHUNK_SIZE]);
        current_chunk_ = chunks_.back().get();
        chunk_offset_ = 0;
    }
    
    std::vector<std::unique_ptr<char[]>> chunks_;
    char* current_chunk_;
    size_t chunk_offset_;
    size_t total_allocated_ = 0;
};