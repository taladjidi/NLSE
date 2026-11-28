#include "pool.h"

#include <pthread.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <mutex>
#include <system_error>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <sched.h>
#endif

namespace nlse::pool {
namespace {

// How long a thread polls a changing counter before it sleeps on it: kernels
// called back to back skip the wake, a transform does not hold the cores.
// Timed, as 2000 pauses took 32 us on a Zen 2 and 0.6 us on an M3 Max.
constexpr std::chrono::microseconds SPIN_TIME{20};
constexpr int POLLS_PER_CLOCK_READ = 64;

struct Job {
    Task task;
    void *context;
    std::size_t count;
    std::atomic<std::size_t> next{0};
};

struct State {
    std::mutex call;  // one parallel_for from outside the pool at a time
    std::vector<std::thread> *workers = new std::vector<std::thread>;
    std::atomic<std::uint32_t> generation{0};  // raised once per job
    std::atomic<std::size_t> running{0};       // workers still in the job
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

// Returns the first value of `counter` other than `seen`.
template <class T>
T wait_change(const std::atomic<T> &counter, T seen) {
    auto deadline = std::chrono::steady_clock::now() + SPIN_TIME;
    for (int poll = 1;; ++poll) {
        T now = counter.load(std::memory_order_acquire);
        if (now != seen) {
            return now;
        } else if (poll % POLLS_PER_CLOCK_READ == 0 &&
                   std::chrono::steady_clock::now() >= deadline) {
            break;
        } else {
            pause_once();
        }
    }
    counter.wait(seen, std::memory_order_acquire);
    return counter.load(std::memory_order_acquire);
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
            state->running.notify_one();
        } else {
            continue;
        }
    }
}

void prepare_fork();
void after_fork_in_parent();
void after_fork_in_child();

State *make_state() {
    pthread_atfork(prepare_fork, after_fork_in_parent, after_fork_in_child);
    return new State;
}

State &state() {
    // Never destroyed: a joinable std::thread destroyed at exit terminates.
    static State *const shared = make_state();
    return *shared;
}

// A fork between two jobs: the child keeps the lock's owner and no workers.
void prepare_fork() { state().call.lock(); }
void after_fork_in_parent() { state().call.unlock(); }
void after_fork_in_child() {
    State &shared = state();
    shared.workers = new std::vector<std::thread>;  // the parent's: not ours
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
    shared.generation.notify_all();
    for (std::thread &worker : *shared.workers) {
        worker.join();
    }
    shared.workers->clear();
    shared.stopping.store(false, std::memory_order_release);
}

// Makes the pool `threads() - 1` workers, under `call`. 0, or -1 on failure.
int resize(State &shared) {
    std::size_t target = static_cast<std::size_t>(threads()) - 1;
    if (shared.workers->size() == target) {
        return 0;
    } else {
        retire_workers(shared);
    }
    std::uint32_t seen = shared.generation.load(std::memory_order_acquire);
    try {
        while (shared.workers->size() < target) {
            shared.workers->emplace_back(worker_loop, &shared, seen);
        }
    } catch (const std::system_error &) {
        retire_workers(shared);
        return -1;
    }
    return 0;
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
        std::lock_guard<std::mutex> lock(shared.call);
        if (resize(shared) != 0) {
            return -1;
        } else if (shared.workers->empty()) {
            run_serially(count, task, context);
            return 0;
        } else {
            Job job{task, context, count};
            shared.job = &job;
            shared.running.store(shared.workers->size(), std::memory_order_relaxed);
            shared.generation.fetch_add(1, std::memory_order_release);
            shared.generation.notify_all();
            take_indices(job);
            std::size_t left = shared.running.load(std::memory_order_acquire);
            while (left != 0) {
                left = wait_change(shared.running, left);
            }
            return 0;
        }
    }
}

}  // namespace nlse::pool
