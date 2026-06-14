#pragma once

#include <cstddef>
#include <mutex>
#include <unordered_map>
#include <vector>
#include <cuda_runtime_api.h>

namespace jax_callback {

// Caching allocator for pinned (page-locked) host memory. cudaMallocHost /
// cudaFreeHost are expensive (they page-lock and register the region with the
// driver), so instead of freeing a block we round its size up to a power of two
// and keep it on a free list keyed by that capacity. Subsequent allocations of
// the same bucket reuse a recycled block, so after warmup we stop calling into
// the CUDA runtime entirely. Blocks are never returned to the OS — like the
// callback registry, the pool intentionally lives for the process lifetime.
//
// Thread-safe: callbacks may run concurrently. Note that recycling is only
// stream-safe under the single-stream, sync-before-reuse pattern used by the
// callback (a block is handed back via the capsule deleter only after the
// owning copy has been synchronized). If callbacks ever run on multiple
// streams concurrently, free() would need to record a CUDA event and defer
// reuse until it completes.
class PinnedPool {
    std::mutex mu_;
    std::unordered_map<size_t, std::vector<void*>> free_;  // capacity -> free blocks
    std::unordered_map<void*, size_t> live_;               // outstanding ptr -> capacity

    static size_t round_up_pow2(size_t n) {
        size_t b = 256;  // minimum bucket
        while (b < n) b <<= 1;
        return b;
    }

public:
    // On success stores the block in *out and returns cudaSuccess. The block has
    // capacity >= nbytes (rounded up to a power of two).
    cudaError_t alloc(size_t nbytes, void** out) {
        size_t cap = round_up_pow2(nbytes);
        void* p = nullptr;
        {
            std::lock_guard<std::mutex> g(mu_);
            auto it = free_.find(cap);
            if (it != free_.end() && !it->second.empty()) {
                p = it->second.back();
                it->second.pop_back();
            }
        }
        if (!p) {
            // Allocate outside the lock; cudaMallocHost can block.
            cudaError_t err = cudaMallocHost(&p, cap);
            if (err != cudaSuccess) {
                *out = nullptr;
                return err;
            }
        }
        {
            std::lock_guard<std::mutex> g(mu_);
            live_[p] = cap;
        }
        *out = p;
        return cudaSuccess;
    }

    // Return a block to the pool. No CUDA call, so it cannot block.
    void free(void* p) noexcept {
        if (!p) return;
        std::lock_guard<std::mutex> g(mu_);
        auto it = live_.find(p);
        if (it == live_.end()) return;  // not ours (or double free) — ignore
        size_t cap = it->second;
        live_.erase(it);
        free_[cap].push_back(p);
    }
};

inline PinnedPool* pinned_pool() {
    // Leaked deliberately; see PinnedPool comment.
    static PinnedPool* pool = new PinnedPool();
    return pool;
}

// Capsule deleters run under Py_DECREF (GIL held). Returning the block to the
// pinned pool is just a mutex-guarded list push — no CUDA call — so unlike a
// direct cudaFreeHost it can't block, and there's no need to drop the GIL.
inline void return_to_pinned_pool(void* p) noexcept {
    pinned_pool()->free(p);
}

}  // namespace jax_callback
