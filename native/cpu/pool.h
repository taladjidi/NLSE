// The thread pool of libnlse_cpu: no OpenMP runtime in the library. Python
// sets its size through nlse_cpu_set_threads in include/nlse_cpu.h.
#pragma once

#include <cstddef>

namespace nlse::pool {

// One unit of work: called once per index in [0, count), on some thread.
using Task = void (*)(void *context, std::size_t index);

// Runs task(context, i) for every i in [0, count) on the pool and the caller,
// indices taken from an atomic counter. A call from inside a task runs
// serially; calls from outside wait for each other. Tasks must not throw.
// Returns 0, or -1 if the threads could not be made (nothing ran).
int parallel_for(std::size_t count, Task task, void *context);

// Threads a parallel_for runs on, the caller included: at least 1.
int threads();

// Sets that count, applied at the next parallel_for. 0, or -1 if threads < 1.
int set_threads(int threads);

}  // namespace nlse::pool

// FFTW's fftw_threads_set_callback (FFTW 3.3.11 manual, "Usage of
// Multi-threaded FFTW") runs job i as work(data + i * size); adapt with
//   void run_job(void *jobs, std::size_t i)  // jobs = {work, data, size}
// passed to parallel_for(njobs, run_job, &jobs).
