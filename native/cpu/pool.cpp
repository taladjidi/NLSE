#include "pool.h"

#include <pthread.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <exception>
#include <mutex>
#include <new>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <linux/futex.h>
#include <sched.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <climits>
#endif

namespace nlse::pool {
namespace {

// How long a thread polls a changing counter before it sleeps on it: kernels
// called back to back skip the wake, a transform does not hold the cores.
// Timed, as 2000 pauses took 32 us on a Zen 2 and 0.6 us on an M3 Max.
constexpr std::chrono::microseconds SPIN_TIME{20};
constexpr int POLLS_PER_CLOCK_READ = 64;

// The counters threads sleep on: 32 bits, the word a Linux futex waits on.
using Word = std::atomic<std::uint32_t>;
static_assert(sizeof(Word) == sizeof(std::uint32_t) && Word::is_always_lock_free);

struct Job {
    Task task;
    void *context;
    std::size_t count;
    std::atomic<std::size_t> next{0};
};

struct State {
    std::mutex call;  // one parallel_for from outside the pool at a time
    std::vector<std::thread> workers;
    Word generation{0};  // raised once per job
    Word running{0};     // workers still in the job
    std::atomic<bool> stopping{false};
    std::atomic<int> wanted{0};  // 0: every CPU the process may run on
    Job *job = nullptr;
};

thread_local bool inside_task = false;

void pause_once() {
#if defined(__x86_64__)
    __builtin_ia32_pause();
#elif defined(__aarch64__)
    asm volatile("yield");
#else
#error "libnlse_cpu targets x86-64 and arm64"
#endif
}

// Sleeps while `word` holds `seen`, or returns early: the caller reads again.
// On Linux a futex: gcc 16's std::atomic::wait needs GLIBCXX_3.4.35, newer
// than the libstdc++ a conda Python loads first (test_cpu_native_kernels.py).
void sleep_while(const Word &word, std::uint32_t seen) {
#if defined(__linux__)
    syscall(SYS_futex, &word, FUTEX_WAIT_PRIVATE, seen, nullptr, nullptr, 0);
#else
    word.wait(seen, std::memory_order_acquire);
#endif
}

void wake_one(Word &word) {
#if defined(__linux__)
    syscall(SYS_futex, &word, FUTEX_WAKE_PRIVATE, 1, nullptr, nullptr, 0);
#else
    word.notify_one();
#endif
}

void wake_all(Word &word) {
#if defined(__linux__)
    syscall(SYS_futex, &word, FUTEX_WAKE_PRIVATE, INT_MAX, nullptr, nullptr, 0);
#else
    word.notify_all();
#endif
}

// Returns the first value of `counter` other than `seen`.
std::uint32_t wait_change(const Word &counter, std::uint32_t seen) {
    auto deadline = std::chrono::steady_clock::now() + SPIN_TIME;
    for (int poll = 1;; ++poll) {
        std::uint32_t now = counter.load(std::memory_order_acquire);
        if (now != seen) {
            return now;
        } else if (poll % POLLS_PER_CLOCK_READ == 0 &&
                   std::chrono::steady_clock::now() >= deadline) {
            break;
        } else {
            pause_once();
        }
    }
    for (;;) {
        std::uint32_t now = counter.load(std::memory_order_acquire);
        if (now != seen) {
            return now;
        } else {
            sleep_while(counter, seen);
        }
    }
}

void take_indices(Job &job) {
    bool was_inside = inside_task;
    inside_task = true;
    for (;;) {
        std::size_t index = job.next.fetch_add(1, std::memory_order_relaxed);
        if (index >= job.count) {
            break;
        } else {
            job.task(job.context, index);
        }
    }
    inside_task = was_inside;
}

void run_serially(std::size_t count, Task task, void *context) {
    bool was_inside = inside_task;
    inside_task = true;
    for (std::size_t index = 0; index < count; ++index) {
        task(context, index);
    }
    inside_task = was_inside;
}

void worker_loop(State *state, std::uint32_t seen) {
    for (;;) {
        seen = wait_change(state->generation, seen);
        if (state->stopping.load(std::memory_order_acquire)) {
            return;
        } else {
            take_indices(*state->job);
        }
        // The job lives on the caller's stack: nothing reads it after this.
        if (state->running.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            wake_one(state->running);
        } else {
            continue;
        }
    }
}

void prepare_fork();
void after_fork_in_parent();
void after_fork_in_child();

State *make_state(void *storage) {
    pthread_atfork(prepare_fork, after_fork_in_parent, after_fork_in_child);
    return new (storage) State;  // allocates nothing, so throws nothing
}

State &state() {
    // Never destroyed: a joinable std::thread destroyed at exit terminates.
    alignas(State) static unsigned char storage[sizeof(State)];
    static State *const shared = make_state(storage);
    return *shared;
}

// A fork between two jobs: the child keeps the lock's owner and no workers.
void prepare_fork() { state().call.lock(); }
void after_fork_in_parent() { state().call.unlock(); }
void after_fork_in_child() {
    State &shared = state();
    new (&shared.workers) std::vector<std::thread>;  // the parent's: not ours
    shared.running.store(0, std::memory_order_relaxed);
    shared.call.unlock();
}

int usable_cpus() {
#if defined(__linux__)
    cpu_set_t set;
    if (sched_getaffinity(0, sizeof(set), &set) == 0) {
        return std::max(1, CPU_COUNT(&set));
    } else {
        return std::max(1u, std::thread::hardware_concurrency());
    }
#else
    return std::max(1u, std::thread::hardware_concurrency());
#endif
}

void retire_workers(State &shared) {
    shared.stopping.store(true, std::memory_order_release);
    shared.generation.fetch_add(1, std::memory_order_release);
    wake_all(shared.generation);
    for (std::thread &worker : shared.workers) {
        worker.join();
    }
    shared.workers.clear();
    shared.stopping.store(false, std::memory_order_release);
}

// Makes the pool `threads() - 1` workers, under `call`. 0, or -1 on failure.
int resize(State &shared) {
    std::size_t target = static_cast<std::size_t>(threads()) - 1;
    if (shared.workers.size() == target) {
        return 0;
    } else {
        retire_workers(shared);
    }
    std::uint32_t seen = shared.generation.load(std::memory_order_acquire);
    try {
        while (shared.workers.size() < target) {
            shared.workers.emplace_back(worker_loop, &shared, seen);
        }
    } catch (const std::exception &) {  // std::system_error, std::bad_alloc
        retire_workers(shared);
        return -1;
    }
    return 0;
}

// Takes `call` and sizes the pool: 0, or -1 if either threw (`lock` frees
// `call` if it holds it). No exception leaves, so none reaches the C ABI.
int start(State &shared, std::unique_lock<std::mutex> &lock) {
    try {
        lock.lock();
        return resize(shared);
    } catch (const std::exception &) {
        return -1;
    }
}

}  // namespace

int threads() {
    int wanted = state().wanted.load(std::memory_order_relaxed);
    return wanted > 0 ? wanted : usable_cpus();
}

int set_threads(int count) {
    if (count < 1) {
        return -1;
    } else {
        state().wanted.store(count, std::memory_order_relaxed);
        return 0;
    }
}

int parallel_for(std::size_t count, Task task, void *context) {
    if (inside_task || count <= 1) {
        run_serially(count, task, context);
        return 0;
    } else {
        State &shared = state();
        std::unique_lock<std::mutex> lock(shared.call, std::defer_lock);
        if (start(shared, lock) != 0) {
            return -1;
        } else if (shared.workers.empty()) {
            run_serially(count, task, context);
            return 0;
        } else {
            Job job{task, context, count};
            shared.job = &job;
            shared.running.store(static_cast<std::uint32_t>(shared.workers.size()),
                                 std::memory_order_relaxed);
            shared.generation.fetch_add(1, std::memory_order_release);
            wake_all(shared.generation);
            take_indices(job);
            std::uint32_t left = shared.running.load(std::memory_order_acquire);
            while (left != 0) {
                left = wait_change(shared.running, left);
            }
            return 0;
        }
    }
}

}  // namespace nlse::pool
