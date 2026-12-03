#include "pool.h"

#include <pthread.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <exception>
#include <memory>
#include <mutex>
#include <new>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <linux/futex.h>
#include <sched.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace nlse::pool {
namespace {

// How long a thread polls a changing counter before it sleeps on it, so that
// the passes of a step find their workers awake: 100 to 2000 us time alike and
// 20 us loses 9-12% of a 1024^2 step on an M3 Max (docs/optimization-log.md).
// Timed, as 2000 pauses took 32 us on a Zen 2 and 0.6 us on an M3 Max.
constexpr std::chrono::microseconds SPIN_TIME{300};
constexpr int POLLS_PER_CLOCK_READ = 64;
// Bytes no two workers' signals share: a cache line of Apple silicon
// (sysctl hw.cachelinesize), two of an x86-64.
constexpr std::size_t CACHE_LINE_BYTES = 128;

// The counters threads sleep on: 32 bits, the word a Linux futex waits on.
using Word = std::atomic<std::uint32_t>;
static_assert(sizeof(Word) == sizeof(std::uint32_t) && Word::is_always_lock_free);

// A counter one thread waits on. The waiter sets `asleep` before it reads
// `value` again and a waker changes `value` before it reads `asleep`: one of
// the two sees the other, so only a sleeper costs its waker a system call.
struct Signal {
    Word value{0};
    std::atomic<bool> asleep{false};
};

struct Job {
    Task task = nullptr;
    void *context = nullptr;
    std::size_t count = 0;
    std::atomic<std::size_t> next{0};
};

// On its own cache line: the caller writes one worker's signal at a time.
struct alignas(CACHE_LINE_BYTES) Worker {
    Signal signal;  // raised once per job this worker is asked into
    std::thread thread;
};

struct State {
    std::mutex call;  // one parallel_for from outside the pool at a time
    std::vector<std::unique_ptr<Worker>> workers;
    Signal active;  // workers between entering a job and leaving it
    std::atomic<bool> open{false};  // the job takes workers
    std::atomic<bool> stopping{false};
    std::atomic<int> wanted{0};  // 0: every CPU the process may run on
    Job job;  // written by the caller while closed, read by who saw it open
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

// Wakes the one thread that sleeps on `word`. Elsewhere than Linux all of
// them: a libc++ without a native wait keeps sleepers of several words in one
// list, and notify_one could wake another word's.
void wake_sleeper(Word &word) {
#if defined(__linux__)
    syscall(SYS_futex, &word, FUTEX_WAKE_PRIVATE, 1, nullptr, nullptr, 0);
#else
    word.notify_all();
#endif
}

void wake(Signal &signal) {
    if (signal.asleep.load()) {
        wake_sleeper(signal.value);
    } else {
        // Its waiter polls: it reads the new value by itself.
    }
}

// Returns the first value of `signal` other than `seen`.
std::uint32_t wait_change(Signal &signal, std::uint32_t seen) {
    auto deadline = std::chrono::steady_clock::now() + SPIN_TIME;
    for (int poll = 1;; ++poll) {
        std::uint32_t now = signal.value.load(std::memory_order_acquire);
        if (now != seen) {
            return now;
        } else if (poll % POLLS_PER_CLOCK_READ == 0 &&
                   std::chrono::steady_clock::now() >= deadline) {
            break;
        } else {
            pause_once();
        }
    }
    signal.asleep.store(true);
    std::uint32_t now = signal.value.load();
    while (now == seen) {
        sleep_while(signal.value, seen);
        now = signal.value.load();
    }
    signal.asleep.store(false);
    return now;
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

void worker_loop(State *state, Worker *self) {
    std::uint32_t seen = 0;
    for (;;) {
        seen = wait_change(self->signal, seen);
        if (state->stopping.load(std::memory_order_acquire)) {
            return;
        } else {
            // Entered before reading `open`, as the caller closes before it
            // reads `active`: one of the two sees the other.
            state->active.value.fetch_add(1);
        }
        if (state->open.load()) {
            take_indices(state->job);
        } else {
            // Woken after the job closed: its work is done.
        }
        if (state->active.value.fetch_sub(1) == 1) {
            wake(state->active);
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
    new (&shared.workers) std::vector<std::unique_ptr<Worker>>;  // the parent's
    shared.active.value.store(0);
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
    for (auto &worker : shared.workers) {
        worker->signal.value.fetch_add(1);
        wake(worker->signal);
        if (worker->thread.joinable()) {
            worker->thread.join();
        } else {
            // Its thread was never made (resize threw there).
        }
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
    try {
        while (shared.workers.size() < target) {
            shared.workers.push_back(std::make_unique<Worker>());
            Worker *made = shared.workers.back().get();
            made->thread = std::thread(worker_loop, &shared, made);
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
            Job &job = shared.job;
            job.task = task;
            job.context = context;
            job.count = count;
            job.next.store(0, std::memory_order_relaxed);
            shared.open.store(true);
            // The caller takes indices too: count - 1 workers fill the job.
            std::size_t asked = std::min(count - 1, shared.workers.size());
            for (std::size_t i = 0; i < asked; ++i) {
                shared.workers[i]->signal.value.fetch_add(1);
                wake(shared.workers[i]->signal);
            }
            take_indices(job);
            shared.open.store(false);
            std::uint32_t left = shared.active.value.load();
            while (left != 0) {
                left = wait_change(shared.active, left);
            }
            return 0;
        }
    }
}

}  // namespace nlse::pool
