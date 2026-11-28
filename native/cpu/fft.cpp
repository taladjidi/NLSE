// The CPU transforms on FFTW 3.3.11, its threads on the core's pool. Planning
// holds one lock (FFTW's planner is not thread-safe); execution takes none:
// the new-array execute is (https://www.fftw.org/fftw3_doc/Thread-safety.html).
#include "nlse_cpu_fft.h"

#include <fftw3.h>
#include <pthread.h>

#include "pool.h"

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <new>
#include <vector>

namespace {

// FFTW's flags for each NLSE_CPU_FFT_* planner, in their order.
constexpr unsigned PLANNER_FLAGS[] = {FFTW_ESTIMATE, FFTW_MEASURE, FFTW_MEASURE | FFTW_WISDOM_ONLY};
constexpr int PLANNERS = sizeof(PLANNER_FLAGS) / sizeof(PLANNER_FLAGS[0]);

// Points one FFTW execution covers at most: one 1024x1024 grid. Batches of
// smaller transforms are planned as FFTW loops up to it, the rest looped here.
constexpr std::int64_t CHUNK_POINTS = std::int64_t{1} << 20;

// One axis: its length and its stride, in elements, in and out alike.
struct Axis {
  std::ptrdiff_t n;
  std::ptrdiff_t stride;
};

// FFTW's API for one precision.
template <typename Real>
struct Fftw;

template <>
struct Fftw<float> {
  using Plan = fftwf_plan;
  using Complex = fftwf_complex;
  using Dim = fftwf_iodim64;
  static constexpr auto plan_guru = fftwf_plan_guru64_dft;
  static constexpr auto execute = fftwf_execute_dft;
  static constexpr auto destroy = fftwf_destroy_plan;
  static constexpr auto alignment_of = fftwf_alignment_of;
  static constexpr auto with_threads = fftwf_plan_with_nthreads;
  static constexpr auto init_threads = fftwf_init_threads;
  static constexpr auto set_callback = fftwf_threads_set_callback;
  static constexpr auto forget_wisdom = fftwf_forget_wisdom;
  static constexpr auto import_wisdom = fftwf_import_wisdom_from_string;
  static constexpr auto export_wisdom = fftwf_export_wisdom_to_string;
  static constexpr auto allocate = fftwf_malloc;
  static constexpr auto release = fftwf_free;
};

template <>
struct Fftw<double> {
  using Plan = fftw_plan;
  using Complex = fftw_complex;
  using Dim = fftw_iodim64;
  static constexpr auto plan_guru = fftw_plan_guru64_dft;
  static constexpr auto execute = fftw_execute_dft;
  static constexpr auto destroy = fftw_destroy_plan;
  static constexpr auto alignment_of = fftw_alignment_of;
  static constexpr auto with_threads = fftw_plan_with_nthreads;
  static constexpr auto init_threads = fftw_init_threads;
  static constexpr auto set_callback = fftw_threads_set_callback;
  static constexpr auto forget_wisdom = fftw_forget_wisdom;
  static constexpr auto import_wisdom = fftw_import_wisdom_from_string;
  static constexpr auto export_wisdom = fftw_export_wisdom_to_string;
  static constexpr auto allocate = fftw_malloc;
  static constexpr auto release = fftw_free;
};

std::mutex planner_lock;

// A fork mid-plan: the child takes the lock unowned (as pool.cpp's `call`).
void lock_planner() { planner_lock.lock(); }
void unlock_planner() { planner_lock.unlock(); }

// FFTW's parallel loop ("Usage of Multi-threaded FFTW"): job i is work(data + i * size).
struct Jobs {
  void *(*work)(char *);
  char *data;
  std::size_t size;
};

void run_job(void *context, std::size_t index) {
  auto *jobs = static_cast<Jobs *>(context);
  jobs->work(jobs->data + index * jobs->size);
}

void pool_loop(void *(*work)(char *), char *data, std::size_t size, int njobs, void *) {
  Jobs jobs{work, data, size};
  const auto count = static_cast<std::size_t>(njobs);
  if (nlse::pool::parallel_for(count, run_job, &jobs) != 0) {
    for (std::size_t index = 0; index < count; ++index) run_job(&jobs, index);
  } else {
    // every job ran on the pool
  }
}

// Registers the planner lock's fork handlers once, for both precisions: 0 if
// done. The pool registers its own first, so a fork takes planner_lock before
// the pool's `call` (prepare handlers run last-registered first), the order a
// planning thread takes them in.
int register_after_pool() {
  (void)nlse::pool::threads();  // makes the pool, which registers its handlers
  return pthread_atfork(lock_planner, unlock_planner, unlock_planner);
}

int register_fork_handlers() {
  static const int registered = register_after_pool();
  return registered;
}

// FFTW's threads for one precision, on the pool: nonzero once ready.
template <typename Real>
int start_threads() {
  using F = Fftw<Real>;
  if (register_fork_handlers() != 0 || F::init_threads() == 0) return 0;
  F::set_callback(pool_loop, nullptr);
  return 1;
}

}  // namespace

struct nlse_cpu_fft_plan {
  int precision;
  int sign;
  unsigned flags;
  int threads;
  bool empty;                              // a looped length 0: nothing to plan or run
  bool staged;                             // NLSE_CPU_FFT_STAGED: one row an execution
  std::vector<Axis> transformed;           // in `axes` order
  std::vector<Axis> chunk;                 // looped by FFTW, CHUNK_POINTS at most
  std::vector<Axis> outer;                 // looped here, one execution each
  std::int64_t executions;                 // of the outer loops: the product of their n
  std::int64_t extent;                     // elements of one execution, first to past last
  void *aligned;                           // for data FFTW sees as aligned
  std::atomic<void *> unaligned{nullptr};  // for other data: see unaligned_plan
};

namespace {

template <typename Real>
std::vector<typename Fftw<Real>::Dim> fftw_dims(const std::vector<Axis> &axes) {
  std::vector<typename Fftw<Real>::Dim> dims;
  for (const Axis &axis : axes) dims.push_back({axis.n, axis.stride, axis.stride});
  return dims;
}

// Plans on scratch of one execution's extent into *made, a staged plan from
// one aligned buffer into another; the caller holds planner_lock. A status:
// ENOMEM where the scratch or `learned` cannot be had.
template <typename Real>
int make_plan(const nlse_cpu_fft_plan &plan, unsigned flags, const char *wisdom, char **learned,
              void **made) {
  using F = Fftw<Real>;
  static const int threads_ready = start_threads<Real>();
  if (threads_ready == 0) return NLSE_CPU_FFT_EPLAN;
  const auto dims = fftw_dims<Real>(plan.transformed);  // first: these may throw
  const auto loops = fftw_dims<Real>(plan.chunk);
  const auto bytes = sizeof(typename F::Complex) * static_cast<std::size_t>(plan.extent);
  auto *scratch = static_cast<typename F::Complex *>(F::allocate(bytes));
  auto *out = plan.staged ? static_cast<typename F::Complex *>(F::allocate(bytes)) : scratch;
  if (scratch == nullptr || out == nullptr) {
    F::release(scratch);
    if (out != scratch) F::release(out);
    return NLSE_CPU_FFT_ENOMEM;
  }
  if (wisdom != nullptr && F::import_wisdom(wisdom) == 0) {
    F::forget_wisdom();  // not this build's wisdom: planned afresh
  } else {
    // imported, or none given
  }
  F::with_threads(plan.threads);
  typename F::Plan planned = F::plan_guru(static_cast<int>(dims.size()), dims.data(),
                                          static_cast<int>(loops.size()), loops.data(), scratch,
                                          out, plan.sign, flags);
  int status = NLSE_CPU_FFT_OK;
  if (planned == nullptr) {
    status = (flags & FFTW_WISDOM_ONLY) != 0 ? NLSE_CPU_FFT_ENOWISDOM : NLSE_CPU_FFT_EPLAN;
  } else if (learned != nullptr && (*learned = F::export_wisdom()) == nullptr) {
    F::destroy(planned);
    planned = nullptr;
    status = NLSE_CPU_FFT_ENOMEM;
  } else {
    // planned, and its wisdom exported where asked for
  }
  // Later plans would reuse what this one measured: an ESTIMATE plan then
  // depends on the plans before it, and two strides may round differently.
  F::forget_wisdom();
  if (out != scratch) F::release(out);
  F::release(scratch);
  *made = planned;
  return status;
}

int make_plan_of(const nlse_cpu_fft_plan &plan, unsigned flags, const char *wisdom,
                 char **learned, void **made) {
  if (plan.precision == NLSE_CPU_FFT_COMPLEX64) {
    return make_plan<float>(plan, flags, wisdom, learned, made);
  }
  return make_plan<double>(plan, flags, wisdom, learned, made);
}

template <typename Real>
void destroy_plan(void *made) {
  if (made != nullptr) Fftw<Real>::destroy(static_cast<typename Fftw<Real>::Plan>(made));
}

// Destroys the FFTW plans a plan holds; the caller holds planner_lock.
void destroy_plans(nlse_cpu_fft_plan &plan) {
  if (plan.precision == NLSE_CPU_FFT_COMPLEX64) {
    destroy_plan<float>(plan.aligned);
    destroy_plan<float>(plan.unaligned.load());
  } else {
    destroy_plan<double>(plan.aligned);
    destroy_plan<double>(plan.unaligned.load());
  }
}

// Whether an outer loop's step moves the data off FFTW's alignment, as
// fftw_alignment_of reports it from an aligned base.
template <typename Real>
bool steps_off_alignment(const nlse_cpu_fft_plan &plan) {
  using F = Fftw<Real>;
  for (const Axis &axis : plan.outer) {
    const auto bytes = static_cast<std::uintptr_t>(axis.stride) * sizeof(typename F::Complex);
    if (F::alignment_of(reinterpret_cast<Real *>(bytes)) != 0) return true;
  }
  return false;
}

// A batch whose steps fall off the alignment gets its plan for unaligned data
// with the aligned one, planned as it was and into the same `learned`, so a
// later process plans it from wisdom. A staged plan's rows get it on first use.
int plan_twin(nlse_cpu_fft_plan &plan, const char *wisdom, char **learned) {
  const bool off = plan.precision == NLSE_CPU_FFT_COMPLEX64 ? steps_off_alignment<float>(plan)
                                                           : steps_off_alignment<double>(plan);
  if (plan.empty || plan.staged || !off) return NLSE_CPU_FFT_OK;
  std::unique_ptr<char, void (*)(void *)> known(learned != nullptr ? *learned : nullptr, std::free);
  if (learned != nullptr) *learned = nullptr;  // the twin's export holds `known`
  void *twin = nullptr;
  const int status = make_plan_of(plan, plan.flags | FFTW_UNALIGNED,
                                  known != nullptr ? known.get() : wisdom, learned, &twin);
  plan.unaligned.store(twin, std::memory_order_release);
  return status;
}

// The plan for data of any alignment where plan_twin made none: data off the
// alignment at its base (a view), or a staged row. ESTIMATE plans it in
// milliseconds, the same plan in every process, where MEASURE took seconds
// on the execution path and kept nothing.
void *unaligned_plan(nlse_cpu_fft_plan &plan) {
  void *made = plan.unaligned.load(std::memory_order_acquire);
  if (made != nullptr) return made;
  std::lock_guard<std::mutex> hold(planner_lock);
  made = plan.unaligned.load(std::memory_order_relaxed);
  if (made == nullptr) {
    make_plan_of(plan, FFTW_ESTIMATE | FFTW_UNALIGNED, nullptr, nullptr, &made);
    plan.unaligned.store(made, std::memory_order_release);
  } else {
    // another thread planned it while this one waited for the lock
  }
  return made;
}

// The calling thread's aligned buffer of `points` at least, kept for its next
// rows and freed when it exits; nullptr where it cannot grow.
template <typename Real>
typename Fftw<Real>::Complex *thread_buffer(std::int64_t points) {
  using F = Fftw<Real>;
  struct Buffer {
    typename F::Complex *data = nullptr;
    std::int64_t points = 0;
    ~Buffer() { F::release(data); }
  };
  thread_local Buffer buffer;
  if (points > buffer.points) {
    F::release(buffer.data);
    buffer.data = static_cast<typename F::Complex *>(
        F::allocate(sizeof(typename F::Complex) * static_cast<std::size_t>(points)));
    buffer.points = buffer.data == nullptr ? 0 : points;
  } else {
    // large enough already: no allocation in a steady loop
  }
  return buffer.data;
}

// A staged row: copied whole into the thread's buffer, so that it is read in
// order, then transformed out of place from there back into the array.
template <typename Real>
int execute_staged(nlse_cpu_fft_plan &plan, void *made, typename Fftw<Real>::Complex *array) {
  using F = Fftw<Real>;
  auto *row = thread_buffer<Real>(plan.extent);
  if (row == nullptr) return NLSE_CPU_FFT_ENOMEM;
  std::memcpy(row, array, sizeof(typename F::Complex) * static_cast<std::size_t>(plan.extent));
  F::execute(static_cast<typename F::Plan>(made), row, array);
  return NLSE_CPU_FFT_OK;
}

template <typename Real>
int execute_one(nlse_cpu_fft_plan &plan, typename Fftw<Real>::Complex *array) {
  using F = Fftw<Real>;
  void *made = F::alignment_of(reinterpret_cast<Real *>(array)) == 0 ? plan.aligned
                                                                    : unaligned_plan(plan);
  if (made == nullptr) return NLSE_CPU_FFT_EPLAN;
  if (plan.staged) return execute_staged<Real>(plan, made, array);
  F::execute(static_cast<typename F::Plan>(made), array, array);
  return NLSE_CPU_FFT_OK;
}

// One execution per index of the outer loops, the first loop fastest; the
// index is taken apart from a count, so that a call allocates nothing.
template <typename Real>
int execute(nlse_cpu_fft_plan &plan, void *data) {
  auto *base = static_cast<typename Fftw<Real>::Complex *>(data);
  if (plan.empty) return NLSE_CPU_FFT_OK;
  for (std::int64_t count = 0; count < plan.executions; ++count) {
    std::ptrdiff_t offset = 0;
    std::int64_t rest = count;
    for (const Axis &axis : plan.outer) {
      offset += (rest % axis.n) * axis.stride;
      rest /= axis.n;
    }
    const int status = execute_one<Real>(plan, base + offset);
    if (status != NLSE_CPU_FFT_OK) return status;
  }
  return NLSE_CPU_FFT_OK;
}

bool valid_layout(int ndim, const int64_t *shape, const int64_t *strides, int rank,
                  const int *axes) {
  if (ndim < 1 || shape == nullptr || strides == nullptr || axes == nullptr) return false;
  if (rank < 1 || rank > ndim) return false;
  for (int i = 0; i < ndim; ++i) {
    if (shape[i] < 0 || strides[i] < 1) return false;
  }
  for (int i = 0; i < rank; ++i) {
    if (axes[i] < 0 || axes[i] >= ndim || shape[axes[i]] < 1) return false;
    for (int j = 0; j < i; ++j) {
      if (axes[j] == axes[i]) return false;  // an axis given twice
    }
  }
  return true;
}

// The largest divisor of n no larger than limit (>= 1).
std::ptrdiff_t largest_divisor(std::ptrdiff_t n, std::ptrdiff_t limit) {
  for (std::ptrdiff_t d = limit; d > 1; --d) {
    if (n % d == 0) return d;
  }
  return 1;
}

// Gives FFTW the looped axes, last first, while one execution stays within
// CHUNK_POINTS, splitting the axis that crosses it by a divisor of its length.
// A staged plan gives it none: one row an execution.
void split_batch(nlse_cpu_fft_plan &plan, const std::vector<Axis> &looped, std::int64_t points) {
  std::int64_t room = plan.staged || points >= CHUNK_POINTS ? 1 : CHUNK_POINTS / points;
  for (auto axis = looped.rbegin(); axis != looped.rend(); ++axis) {
    if (axis->n <= room) {
      plan.chunk.push_back(*axis);
      room /= axis->n;
    } else {
      const std::ptrdiff_t part = largest_divisor(axis->n, room);
      if (part > 1) plan.chunk.push_back({part, axis->stride});
      plan.outer.push_back({axis->n / part, axis->stride * part});
      room = 1;
    }
  }
}

// Splits the array's axes into the transformed ones, in `axes` order, and the
// looped ones, then the looped into FFTW's chunk and the outer loops; sets
// the extent. False where an extent overflows.
bool lay_out(nlse_cpu_fft_plan &plan, int ndim, const int64_t *shape, const int64_t *strides,
             int rank, const int *axes) {
  std::vector<bool> is_transformed(static_cast<std::size_t>(ndim), false);
  std::vector<Axis> looped;
  std::int64_t points = 1;
  for (int i = 0; i < rank; ++i) {
    is_transformed[static_cast<std::size_t>(axes[i])] = true;
    plan.transformed.push_back({shape[axes[i]], strides[axes[i]]});
    if (__builtin_mul_overflow(points, shape[axes[i]], &points)) return false;
  }
  for (int i = 0; i < ndim; ++i) {
    if (!is_transformed[static_cast<std::size_t>(i)]) {
      looped.push_back({shape[i], strides[i]});
      plan.empty = plan.empty || shape[i] == 0;
    } else {
      // listed above, in the order of `axes`
    }
  }
  if (plan.empty) return true;
  split_batch(plan, looped, points);
  plan.executions = 1;
  for (const Axis &axis : plan.outer) plan.executions *= axis.n;  // at most the array's points
  plan.extent = 1;
  for (const auto *axes_of : {&plan.transformed, &plan.chunk}) {
    for (const Axis &axis : *axes_of) {
      std::int64_t span = 0;
      if (__builtin_mul_overflow(axis.n - 1, axis.stride, &span) ||
          __builtin_add_overflow(plan.extent, span, &plan.extent)) {
        return false;
      }
    }
  }
  return true;
}

// Lays the plan out and plans it, with its twin where it needs one: a status.
int laid_out_and_planned(nlse_cpu_fft_plan &plan, int ndim, const int64_t *shape,
                         const int64_t *strides, int rank, const int *axes, const char *wisdom,
                         char **learned) {
  if (!lay_out(plan, ndim, shape, strides, rank, axes)) {
    return NLSE_CPU_FFT_EINVAL;  // an extent past int64: no array has it
  }
  if (plan.empty) return NLSE_CPU_FFT_OK;
  std::lock_guard<std::mutex> hold(planner_lock);
  const int status = make_plan_of(plan, plan.flags, wisdom, learned, &plan.aligned);
  if (status != NLSE_CPU_FFT_OK) return status;
  return plan_twin(plan, wisdom, learned);
}

// Destroys a plan and its FFTW plans: a status. Where the lock cannot be
// taken, the FFTW plans are left (they are destroyed under it) and EPLAN said.
int release(nlse_cpu_fft_plan *plan) {
  int status = NLSE_CPU_FFT_OK;
  try {
    std::lock_guard<std::mutex> hold(planner_lock);
    destroy_plans(*plan);
  } catch (const std::exception &) {  // std::system_error
    status = NLSE_CPU_FFT_EPLAN;
  }
  delete plan;
  return status;
}

}  // namespace

int nlse_cpu_fft_plan_create(int precision, int ndim, const int64_t *shape,
                             const int64_t *strides, int rank, const int *axes, int direction,
                             int planner, int threads, const char *wisdom, char **learned,
                             nlse_cpu_fft_plan **plan) {
  if (plan == nullptr || !valid_layout(ndim, shape, strides, rank, axes)) {
    return NLSE_CPU_FFT_EINVAL;
  }
  if (precision != NLSE_CPU_FFT_COMPLEX64 && precision != NLSE_CPU_FFT_COMPLEX128) {
    return NLSE_CPU_FFT_EINVAL;
  }
  const bool staged = (planner & NLSE_CPU_FFT_STAGED) != 0;
  planner &= ~NLSE_CPU_FFT_STAGED;
  if ((direction != NLSE_CPU_FFT_FORWARD && direction != NLSE_CPU_FFT_BACKWARD) ||
      planner < 0 || planner >= PLANNERS || threads < 1) {
    return NLSE_CPU_FFT_EINVAL;
  }
  if (staged && (rank != 1 || strides[axes[0]] != 1)) return NLSE_CPU_FFT_EINVAL;
  if (learned != nullptr) *learned = nullptr;
  auto *made = new (std::nothrow) nlse_cpu_fft_plan{};
  if (made == nullptr) return NLSE_CPU_FFT_ENOMEM;
  made->precision = precision;
  made->sign = direction;
  made->flags = PLANNER_FLAGS[planner];
  made->threads = threads;
  made->staged = staged;
  int status = NLSE_CPU_FFT_EINVAL;
  try {
    status = laid_out_and_planned(*made, ndim, shape, strides, rank, axes, wisdom, learned);
  } catch (const std::bad_alloc &) {
    status = NLSE_CPU_FFT_ENOMEM;
  } catch (const std::exception &) {  // std::system_error from the lock
    status = NLSE_CPU_FFT_EPLAN;
  }
  if (status != NLSE_CPU_FFT_OK) {
    release(made);
    return status;
  }
  *plan = made;
  return NLSE_CPU_FFT_OK;
}

int nlse_cpu_fft_execute(nlse_cpu_fft_plan *plan, void *data) {
  if (plan == nullptr || data == nullptr) return NLSE_CPU_FFT_EINVAL;
  try {
    if (plan->precision == NLSE_CPU_FFT_COMPLEX64) return execute<float>(*plan, data);
    return execute<double>(*plan, data);
  } catch (const std::bad_alloc &) {  // planning the unaligned plan
    return NLSE_CPU_FFT_ENOMEM;
  } catch (const std::exception &) {  // std::system_error from the lock
    return NLSE_CPU_FFT_EPLAN;
  }
}

int nlse_cpu_fft_plan_destroy(nlse_cpu_fft_plan *plan) {
  if (plan == nullptr) return NLSE_CPU_FFT_OK;
  return release(plan);
}

void nlse_cpu_fft_free_string(char *string) { std::free(string); }

int nlse_cpu_fft_version(char *buffer, size_t size) {
  const std::size_t length = std::strlen(fftwf_version);
  if (buffer == nullptr || size <= length) return NLSE_CPU_FFT_EINVAL;
  std::memcpy(buffer, fftwf_version, length + 1);
  return NLSE_CPU_FFT_OK;
}
