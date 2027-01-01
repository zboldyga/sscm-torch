/* emu.h: C++20 warp-synchronous CPU emulator for `sscm/cuda/kernels.cu`.
 *
 * Compiles `kernels.cu` unchanged on macOS, Linux, and Windows CPUs (`clang++` / `g++` `-std=c++20`)
 * for deterministic correctness, bounds-check, and sanitizer verification on machines without a CUDA GPU.
 *
 * Execution model:
 * - Grid blocks `(by, bx)` execute sequentially; within each block, all `blockDim.x` threads run as OS threads.
 * - Warp collectives (`__shfl_*`, `__ballot_sync`, `__syncwarp`) synchronize at a 32-thread `std::barrier`,
 *   immediately catching partial-warp collective bugs via deadlock rather than silent undefined behavior.
 * - `__syncthreads()` synchronizes at a block-wide `std::barrier`. Threads returning early drop out cleanly.
 */
#pragma once

#ifndef _ALLOW_COMPILER_AND_STL_VERSION_MISMATCH
#define _ALLOW_COMPILER_AND_STL_VERSION_MISMATCH 1
#endif

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>
#ifndef _WIN32
#include <pthread.h>
#endif

using std::isfinite;
using std::isinf;
using std::isnan;
using std::signbit;

#define SSCM_CUDA_EMU 1

#ifdef SSCM_EMU_WAVE64
#ifndef __HIP_PLATFORM_AMD__
#define __HIP_PLATFORM_AMD__ 1
#endif
#define __AMDGCN_WAVEFRONT_SIZE 64
constexpr int SSCM_EMU_WARP_SIZE = 64;
#else
constexpr int SSCM_EMU_WARP_SIZE = 32;
#endif

typedef int8_t             i8;
typedef uint8_t            u8;
typedef uint16_t           u16;
typedef int32_t            i32;
typedef uint32_t           u32;
typedef long long          i64;
typedef unsigned long long u64;

#define SSCM_DEV static inline
#define SSCM_KERNEL extern "C" void
#define __shared__ static
#define __restrict__ __restrict

struct dim3 {
    unsigned x = 1, y = 1, z = 1;
};

namespace sscm_emu {

#ifdef __APPLE__
extern "C" int __ulock_wait(uint32_t operation, void *addr, uint64_t value, uint32_t timeout);
extern "C" int __ulock_wake(uint32_t operation, void *addr, uint64_t wake_value);
inline void futex_wait_u32(std::atomic<u32> &a, u32 val) {
    __ulock_wait(1u | 0x01000000u, &a, static_cast<uint64_t>(val), 0u);
}
inline void futex_wake_one_u32(std::atomic<u32> &a) {
    __ulock_wake(1u | 0x01000000u, &a, 0ULL);
}
inline void futex_wake_all_u32(std::atomic<u32> &a) {
    __ulock_wake(1u | 0x01000000u | 0x00000100u, &a, 0ULL);
}
#else
inline void futex_wait_u32(std::atomic<u32> &a, u32 val) {
    a.wait(val, std::memory_order_relaxed);
}
inline void futex_wake_one_u32(std::atomic<u32> &a) {
    a.notify_one();
}
inline void futex_wake_all_u32(std::atomic<u32> &a) {
    a.notify_all();
}
#endif

class FastBarrier {
    std::atomic<u64> state_{0};
    std::atomic<u32> phase_{0};

public:
    explicit FastBarrier(unsigned count = SSCM_EMU_WARP_SIZE) { reset(count); }

    void reset(unsigned count) {
        u64 c = static_cast<u64>(count & 0xFFFFu);
        state_.store((c << 16) | c, std::memory_order_relaxed);
        phase_.store(0u, std::memory_order_relaxed);
    }

    void arrive_and_wait() {
        u64 s = state_.load(std::memory_order_relaxed);
        for (;;) {
            u32 g = static_cast<u32>(s >> 32);
            u32 exp = static_cast<u32>((s >> 16) & 0xFFFFu);
            u32 rem = static_cast<u32>(s & 0xFFFFu);
            if (rem <= 1u) {
                u64 next = (static_cast<u64>(g + 1u) << 32) | (static_cast<u64>(exp) << 16) | static_cast<u64>(exp);
                if (state_.compare_exchange_weak(s, next, std::memory_order_acq_rel, std::memory_order_relaxed)) {
                    phase_.store(g + 1u, std::memory_order_release);
                    futex_wake_all_u32(phase_);
                    return;
                }
            } else {
                u64 next = (static_cast<u64>(g) << 32) | (static_cast<u64>(exp) << 16) | static_cast<u64>(rem - 1u);
                if (state_.compare_exchange_weak(s, next, std::memory_order_acq_rel, std::memory_order_relaxed)) {
                    while (phase_.load(std::memory_order_acquire) == g) {
                        futex_wait_u32(phase_, g);
                    }
                    return;
                }
            }
        }
    }

    void arrive_and_drop() {
        u64 s = state_.load(std::memory_order_relaxed);
        for (;;) {
            u32 g = static_cast<u32>(s >> 32);
            u32 exp = static_cast<u32>((s >> 16) & 0xFFFFu);
            u32 rem = static_cast<u32>(s & 0xFFFFu);
            u32 new_exp = exp > 0u ? (exp - 1u) : 0u;
            if (rem <= 1u) {
                u64 next =
                    (static_cast<u64>(g + 1u) << 32) | (static_cast<u64>(new_exp) << 16) | static_cast<u64>(new_exp);
                if (state_.compare_exchange_weak(s, next, std::memory_order_acq_rel, std::memory_order_relaxed)) {
                    phase_.store(g + 1u, std::memory_order_release);
                    futex_wake_all_u32(phase_);
                    return;
                }
            } else {
                u64 next = (static_cast<u64>(g) << 32) | (static_cast<u64>(new_exp) << 16) | static_cast<u64>(rem - 1u);
                if (state_.compare_exchange_weak(s, next, std::memory_order_acq_rel, std::memory_order_relaxed)) {
                    return;
                }
            }
        }
    }
};

struct Warp {
    FastBarrier bar{SSCM_EMU_WARP_SIZE};
    u64 slots[SSCM_EMU_WARP_SIZE];
};

inline thread_local dim3 tid, bid;
inline dim3 bdim, gdim;
inline thread_local int warp_id = 0, lane_id = 0;
inline thread_local Warp *warps = nullptr;
inline thread_local FastBarrier *block_bar = nullptr;

class ThreadPool {
    std::mutex mu_;
    unsigned num_workers_ = 0;
    const std::function<void(unsigned)> *task_ = nullptr;
    unsigned active_bx_ = 0;
    std::atomic<u32> gen_{0};
    std::atomic<u32> rem_{0};
    std::atomic<u32> done_gen_{0};

    void ensure_workers(unsigned need) {
        u32 cur_gen = gen_.load(std::memory_order_relaxed);
        while (num_workers_ < need) {
            unsigned t = ++num_workers_;
            std::thread([this, t, cur_gen]() mutable {
                u32 my_gen = cur_gen;
                for (;;) {
                    u32 g = gen_.load(std::memory_order_acquire);
                    while (g == my_gen) {
                        futex_wait_u32(gen_, my_gen);
                        g = gen_.load(std::memory_order_acquire);
                    }
                    my_gen = g;
                    if (t < active_bx_) {
                        (*task_)(t);
                    }
                    if (rem_.fetch_sub(1u, std::memory_order_acq_rel) == 1u) {
                        done_gen_.fetch_add(1u, std::memory_order_release);
                        futex_wake_one_u32(done_gen_);
                    }
                }
            }).detach();
        }
    }

public:
    void dispatch(unsigned bx, const std::function<void(unsigned)> &fn) {
        if (bx == 0u) return;
        if (bx == 1u) {
            fn(0u);
            return;
        }
        std::lock_guard<std::mutex> lk(mu_);
        ensure_workers(bx - 1u);
        task_ = &fn;
        active_bx_ = bx;
        u32 dg = done_gen_.load(std::memory_order_relaxed);
        rem_.store(num_workers_, std::memory_order_relaxed);
        gen_.fetch_add(1u, std::memory_order_release);
        futex_wake_all_u32(gen_);

        fn(0u);

        while (done_gen_.load(std::memory_order_acquire) == dg) {
            futex_wait_u32(done_gen_, dg);
        }
    }
};

inline ThreadPool *g_pool_ptr = nullptr;
inline std::mutex g_pool_init_mu;

#ifndef _WIN32
inline void reset_pool_after_fork() { g_pool_ptr = nullptr; }
#endif

inline ThreadPool &global_pool() {
    std::lock_guard<std::mutex> lk(g_pool_init_mu);
    if (!g_pool_ptr) {
#ifndef _WIN32
        static bool atfork_registered = false;
        if (!atfork_registered) {
            pthread_atfork(nullptr, nullptr, reset_pool_after_fork);
            atfork_registered = true;
        }
#endif
        g_pool_ptr = new ThreadPool();
    }
    return *g_pool_ptr;
}

template <class T>
inline u64 to_bits(T v) {
    u64 b = 0;
    std::memcpy(&b, &v, sizeof(T));
    return b;
}

template <class T>
inline T from_bits(u64 b) {
    T v;
    std::memcpy(&v, &b, sizeof(T));
    return v;
}

template <class T>
inline T shfl_exchange(T v, int src_lane) {
    Warp &w = warps[warp_id];
    w.slots[lane_id] = to_bits(v);
    w.bar.arrive_and_wait();
    u64 raw = (src_lane < 0 || src_lane >= SSCM_EMU_WARP_SIZE) ? to_bits(v) : w.slots[src_lane];
    w.bar.arrive_and_wait();
    return from_bits<T>(raw);
}

template <class... P, class... A>
inline void invoke(void (*fn)(P...), A... args) {
    fn(((P)args)...);
}

struct BlockCtx {
    std::unique_ptr<Warp[]> ws;
    FastBarrier bb;

    void init(unsigned nw, unsigned ws_u, unsigned bx) {
        ws.reset(new Warp[nw]);
        reset(nw, ws_u, bx);
    }

    void reset(unsigned nw, unsigned ws_u, unsigned bx) {
        for (unsigned w = 0; w < nw; w++) {
            ws[w].bar.reset(ws_u);
        }
        bb.reset(bx);
    }
};

template <class F>
inline void launch(unsigned gx, unsigned gy, unsigned bx, F body) {
    u64 total_blocks = static_cast<u64>(gx) * static_cast<u64>(gy);
    if (total_blocks == 0u || bx == 0u) return;
    gdim = {gx, gy, 1};
    bdim = {bx, 1, 1};
    constexpr unsigned ws_u = (unsigned)SSCM_EMU_WARP_SIZE;
    unsigned nw = (bx + ws_u - 1u) / ws_u;

    BlockCtx ctx[2];
    ctx[0].init(nw, ws_u, bx);
    if (total_blocks > 1u) {
        ctx[1].init(nw, ws_u, bx);
    }
    FastBarrier grid_bar(bx);

    std::function<void(unsigned)> runner = [&](unsigned t) {
        int w_id = static_cast<int>(t / ws_u);
        int l_id = static_cast<int>(t % ws_u);
        u64 blk = 0;
        for (unsigned by = 0; by < gy; by++) {
            for (unsigned bxi = 0; bxi < gx; bxi++, blk++) {
                BlockCtx &cur = ctx[blk & 1u];
                tid = {t, 0, 0};
                bid = {bxi, by, 0};
                warp_id = w_id;
                lane_id = l_id;
                warps = cur.ws.get();
                block_bar = &cur.bb;
                body();
                cur.ws[w_id].bar.arrive_and_drop();
                cur.bb.arrive_and_drop();
                if (blk + 1u < total_blocks) {
                    grid_bar.arrive_and_wait();
                    if (t == 0u) {
                        cur.reset(nw, ws_u, bx);
                    }
                }
            }
        }
    };
    global_pool().dispatch(bx, runner);
}

}  // namespace sscm_emu

#define threadIdx sscm_emu::tid
#define blockIdx  sscm_emu::bid
#define blockDim  sscm_emu::bdim
#define gridDim   sscm_emu::gdim

template <class T>
inline T __shfl_sync(unsigned, T v, int src) {
    return sscm_emu::shfl_exchange(v, src & 31);
}

template <class T>
inline T __shfl_up_sync(unsigned, T v, unsigned delta) {
    int src = sscm_emu::lane_id - (int)delta;
    return sscm_emu::shfl_exchange(v, src < 0 ? sscm_emu::lane_id : src);
}

template <class T>
inline T __shfl_down_sync(unsigned, T v, unsigned delta) {
    int src = sscm_emu::lane_id + (int)delta;
    return sscm_emu::shfl_exchange(v, src >= SSCM_EMU_WARP_SIZE ? sscm_emu::lane_id : src);
}

template <class T>
inline T __shfl_xor_sync(unsigned, T v, int mask) {
    return sscm_emu::shfl_exchange(v, sscm_emu::lane_id ^ mask);
}

template <class T>
inline T __shfl(T v, int src, int width = SSCM_EMU_WARP_SIZE) {
    int base = (sscm_emu::lane_id / width) * width;
    return sscm_emu::shfl_exchange(v, base + (src & (width - 1)));
}

template <class T>
inline T __shfl_up(T v, unsigned delta, int width = SSCM_EMU_WARP_SIZE) {
    int sub = sscm_emu::lane_id % width;
    int src = (sub - (int)delta < 0) ? sscm_emu::lane_id : (sscm_emu::lane_id - (int)delta);
    return sscm_emu::shfl_exchange(v, src);
}

template <class T>
inline T __shfl_down(T v, unsigned delta, int width = SSCM_EMU_WARP_SIZE) {
    int sub = sscm_emu::lane_id % width;
    int src = (sub + (int)delta >= width) ? sscm_emu::lane_id : (sscm_emu::lane_id + (int)delta);
    return sscm_emu::shfl_exchange(v, src);
}

template <class T>
inline T __shfl_xor(T v, int mask, int width = SSCM_EMU_WARP_SIZE) {
    (void)width;
    return sscm_emu::shfl_exchange(v, sscm_emu::lane_id ^ mask);
}

inline unsigned __ballot_sync(unsigned, int pred) {
    sscm_emu::Warp &w = sscm_emu::warps[sscm_emu::warp_id];
    w.slots[sscm_emu::lane_id] = pred ? 1ull : 0ull;
    w.bar.arrive_and_wait();
    unsigned mask = 0u;
    for (int i = 0; i < 32 && i < SSCM_EMU_WARP_SIZE; i++) {
        mask |= (unsigned)w.slots[i] << i;
    }
    w.bar.arrive_and_wait();
    return mask;
}

inline u64 __ballot(int pred) {
    sscm_emu::Warp &w = sscm_emu::warps[sscm_emu::warp_id];
    w.slots[sscm_emu::lane_id] = pred ? 1ull : 0ull;
    w.bar.arrive_and_wait();
    u64 mask = 0ull;
    for (int i = 0; i < SSCM_EMU_WARP_SIZE; i++) {
        mask |= (w.slots[i] & 1ull) << i;
    }
    w.bar.arrive_and_wait();
    return mask;
}

inline void __syncwarp(unsigned = 0xffffffffu) {
    sscm_emu::warps[sscm_emu::warp_id].bar.arrive_and_wait();
}

inline void __syncthreads() {
    sscm_emu::block_bar->arrive_and_wait();
}

inline void __threadfence_block() {
    std::atomic_thread_fence(std::memory_order_seq_cst);
}

inline int __popc(u32 x) { return std::popcount(x); }
inline int __popcll(u64 x) { return std::popcount(x); }
inline int __ffs(int x) { return x ? (std::countr_zero((u32)x) + 1) : 0; }
inline int __ffsll(long long x) { return x ? (std::countr_zero((u64)x) + 1) : 0; }
inline int __clz(int x) { return x ? std::countl_zero((u32)x) : 32; }

inline u32 __float_as_uint(float f) {
    u32 u;
    std::memcpy(&u, &f, 4);
    return u;
}

inline float __uint_as_float(u32 u) {
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

template <class T>
inline T atomicAdd(T *p, T v) {
    return std::atomic_ref<T>(*p).fetch_add(v, std::memory_order_relaxed);
}

inline float atomicAdd(float *p, float v) {
    u32 *q = reinterpret_cast<u32 *>(p);
    std::atomic_ref<u32> aq(*q);
    u32 old = aq.load(std::memory_order_relaxed), nw;
    do {
        nw = __float_as_uint(__uint_as_float(old) + v);
    } while (!aq.compare_exchange_weak(old, nw, std::memory_order_relaxed, std::memory_order_relaxed));
    return __uint_as_float(old);
}

inline double atomicAdd(double *p, double v) {
    u64 *q = reinterpret_cast<u64 *>(p);
    std::atomic_ref<u64> aq(*q);
    u64 old = aq.load(std::memory_order_relaxed), nw;
    do {
        double d;
        std::memcpy(&d, &old, 8);
        d += v;
        std::memcpy(&nw, &d, 8);
    } while (!aq.compare_exchange_weak(old, nw, std::memory_order_relaxed, std::memory_order_relaxed));
    double r;
    std::memcpy(&r, &old, 8);
    return r;
}

template <class T>
inline T atomicAnd(T *p, T v) {
    return std::atomic_ref<T>(*p).fetch_and(v, std::memory_order_relaxed);
}

template <class T>
inline T atomicOr(T *p, T v) {
    return std::atomic_ref<T>(*p).fetch_or(v, std::memory_order_relaxed);
}

template <class T>
inline T atomicExch(T *p, T v) {
    return std::atomic_ref<T>(*p).exchange(v, std::memory_order_relaxed);
}

inline int atomicMax(int *p, int v) {
    std::atomic_ref<int> ap(*p);
    int old = ap.load(std::memory_order_relaxed);
    while (old < v && !ap.compare_exchange_weak(old, v, std::memory_order_relaxed, std::memory_order_relaxed)) {
    }
    return old;
}

using std::asinh;
using std::ceil;
using std::expm1;
using std::fabs;
using std::floor;
using std::log1p;
using std::pow;
using std::rint;
using std::sqrt;
using std::trunc;
