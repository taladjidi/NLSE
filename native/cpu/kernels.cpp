// The exported kernels of include/nlse_cpu.h: the ISA chosen at load, the
// field cut into tasks on the pool.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <limits>
#include <tuple>
#include <utility>

#include "kernels.h"
#include "nlse_cpu.h"
#include "nlse_cpu_fft.h"
#include "pool.h"

namespace nlse::kernels {
namespace {

// Elements per task of a kernel that streams memory: the best is the
// machine's, so cpu.py measures it. One per NLSE_CPU_GRAIN_* id.
struct Grain {
    std::atomic<std::size_t> elements{SPAN};
};
Grain grains[NLSE_CPU_GRAINS];

std::size_t grain(int kernel) {
    return grains[kernel].elements.load(std::memory_order_relaxed);
}

bool always() { return true; }

struct Choice {
    const Isa *isa;
    bool (*supported)();
};

#if defined(__x86_64__)
// libgcc's and compiler-rt's checks count AVX only where the OS saves it.
bool has_avx2_fma() {
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
}
bool has_sse41() { return __builtin_cpu_supports("sse4.1"); }

// Best first.
const Choice CHOICES[] = {
    {&avx2::isa, has_avx2_fma}, {&sse41::isa, has_sse41}, {&scalar::isa, always}};
#else
const Choice CHOICES[] = {{&neon::isa, always}, {&scalar::isa, always}};
#endif

const Isa *best() {
    for (const Choice &choice : CHOICES) {
        if (choice.supported()) {
            return choice.isa;
        }
    }
    return &scalar::isa;
}

std::atomic<const Isa *> active{best()};

// A kernel's span form, the arguments it takes before (start, stop), and the
// count cut into tasks of `grain` elements: what every export hands the pool.
template <class... Args>
struct Job {
    void (*span)(Args..., std::size_t start, std::size_t stop);
    std::tuple<Args...> args;
    std::size_t count;
    std::size_t grain;
};

template <class... Args, std::size_t... I>
void call(const Job<Args...> &job, std::size_t start, std::size_t stop,
          std::index_sequence<I...>) {
    job.span(std::get<I>(job.args)..., start, stop);
}

template <class... Args>
void task(void *context, std::size_t index) {
    const Job<Args...> &job = *static_cast<const Job<Args...> *>(context);
    std::size_t start = index * job.grain;
    std::size_t stop = std::min(start + job.grain, job.count);
    call(job, start, stop, std::index_sequence_for<Args...>{});
}

// count / grain rounded up, for any grain >= 1 without overflow.
std::size_t tasks(std::size_t count, std::size_t grain) {
    return count / grain + (count % grain != 0);
}

int status(int pool_status) {
    return pool_status == 0 ? NLSE_CPU_OK : NLSE_CPU_NO_THREADS;
}

template <class... Args>
int run(Job<Args...> &job) {
    return status(pool::parallel_for(tasks(job.count, job.grain), task<Args...>, &job));
}

template <class T>
int square_mod_nl_prop(T *field, std::size_t count, double dz, double alpha,
                       double g, double isat) {
    if (field == nullptr && count != 0) {
        return NLSE_CPU_BAD_ARGUMENT;
    } else {
        Job<T *, const T *, bool, Scalars<T>> job{
            table<T>().step, {field, nullptr, false, at_width<T>(dz, alpha, g, isat)},
            count, SPAN};
        return run(job);
    }
}

template <class T>
int square_mod_nl_prop_v(T *field, const T *potential, int complex_potential,
                         std::size_t count, double dz, double alpha, double g,
                         double isat) {
    if ((field == nullptr || potential == nullptr) && count != 0) {
        return NLSE_CPU_BAD_ARGUMENT;
    } else {
        Job<T *, const T *, bool, Scalars<T>> job{
            table<T>().step,
            {field, potential, complex_potential != 0, at_width<T>(dz, alpha, g, isat)},
            count, SPAN};
        return run(job);
    }
}

template <class T>
int nl_prop(T *field, const T *sq, const T *potential, int complex_potential,
            std::size_t count, double dz, double alpha, double g, double isat) {
    if ((field == nullptr || sq == nullptr) && count != 0) {
        return NLSE_CPU_BAD_ARGUMENT;
    } else {
        Job<T *, const T *, const T *, bool, Scalars<T>> job{
            table<T>().step_given,
            {field, sq, potential, complex_potential != 0,
             at_width<T>(dz, alpha, g, isat)},
            count, SPAN};
        return run(job);
    }
}

template <class T>
int nl_prop_c(T *field, const T *sq1, const T *sq2, const T *potential,
              int complex_potential, std::size_t count, double dz, double alpha,
              double g11, double g12, double isat1, double isat2, double alpha2) {
    if ((field == nullptr || sq1 == nullptr || sq2 == nullptr) && count != 0) {
        return NLSE_CPU_BAD_ARGUMENT;
    } else {
        Job<T *, const T *, const T *, const T *, bool, Scalars<T>> job{
            table<T>().step_coupled,
            {field, sq1, sq2, potential, complex_potential != 0,
             at_width<T>(dz, alpha, g11, isat1, g12, isat2, alpha2)},
            count, SPAN};
        return run(job);
    }
}

// A grid medium's terms are all there: alpha, g and isat, and the other
// component's g12 and isat2 exactly where sq2 is (a step's alpha2 too).
template <class T>
bool medium_complete(const Medium<T> &m, const T *sq2) {
    bool coupled = sq2 != nullptr;
    return m.alpha != nullptr && m.g != nullptr && m.isat != nullptr &&
           (m.g12 != nullptr) == coupled && (m.isat2 != nullptr) == coupled;
}

template <class T>
int grid_nl_prop(T *field, const T *sq1, const T *sq2, const T *potential,
                 int complex_potential, std::size_t count, double dz, Medium<T> medium) {
    if ((field == nullptr || sq1 == nullptr || !medium_complete(medium, sq2) ||
         (medium.alpha2 != nullptr) != (sq2 != nullptr)) &&
        count != 0) {
        return NLSE_CPU_BAD_ARGUMENT;
    } else {
        Job<T *, const T *, const T *, const T *, bool, Medium<T>, T> job{
            table<T>().grid_step,
            {field, sq1, sq2, potential, complex_potential != 0, medium,
             static_cast<T>(dz)},
            count, SPAN};
        return run(job);
    }
}

template <class T>
int grid_rk4_nl_rhs(T *k, const T *field, const T *sq1, const T *sq2,
                    const T *potential, int complex_potential, std::size_t count,
                    Medium<T> medium) {
    if ((k == nullptr || field == nullptr || sq1 == nullptr ||
         !medium_complete(medium, sq2)) &&
        count != 0) {
        return NLSE_CPU_BAD_ARGUMENT;
    } else {
        Job<T *, const T *, const T *, const T *, const T *, bool, Medium<T>> job{
            table<T>().grid_slope,
            {k, field, sq1, sq2, potential, complex_potential != 0, medium},
            count, grain(NLSE_CPU_GRAIN_SLOPE)};
        return run(job);
    }
}

template <class T>
int square_mod(const T *field, T *sq, std::size_t count) {
    if ((field == nullptr || sq == nullptr) && count != 0) {
        return NLSE_CPU_BAD_ARGUMENT;
    } else {
        Job<const T *, T *> job{table<T>().square_mod, {field, sq}, count,
                                grain(NLSE_CPU_GRAIN_SQUARE_MOD)};
        return run(job);
    }
}

template <class T>
int rabi_coupling(T *a1, T *a2, std::size_t count, double dz, double omega) {
    if ((a1 == nullptr || a2 == nullptr) && count != 0) {
        return NLSE_CPU_BAD_ARGUMENT;
    } else {
        double angle = omega * dz;
        Job<T *, T *, double, double> job{table<T>().rabi,
                                          {a1, a2, std::cos(angle), std::sin(angle)},
                                          count, grain(NLSE_CPU_GRAIN_RABI)};
        return run(job);
    }
}

// Tasks of rabi_coupling's grain: it streams the same two components, and n.
template <class T>
int reservoir_step(T *a1, T *a2, T *n, std::size_t count, double amplitude,
                   double decay, double gain, double phase_n, double phase_i) {
    if ((a1 == nullptr || a2 == nullptr || n == nullptr) && count != 0) {
        return NLSE_CPU_BAD_ARGUMENT;
    } else {
        Job<T *, T *, T *, double, double, double, double, double> job{
            table<T>().reservoir,
            {a1, a2, n, amplitude, decay, gain, phase_n, phase_i},
            count,
            grain(NLSE_CPU_GRAIN_RABI)};
        return run(job);
    }
}

template <class T>
int rk4_axpy(T *out, const T *a, double c, const T *k, std::size_t count) {
    if ((out == nullptr || a == nullptr || k == nullptr) && count != 0) {
        return NLSE_CPU_BAD_ARGUMENT;
    } else {
        Job<T *, const T *, T, const T *> job{table<T>().axpy,
                                              {out, a, static_cast<T>(c), k}, count,
                                              grain(NLSE_CPU_GRAIN_AXPY)};
        return run(job);
    }
}

template <class T>
int rk4_nl_rhs(T *k, const T *field, const T *sq1, const T *sq2, const T *potential,
               int complex_potential, std::size_t count, double alpha, double g11,
               double g12, double isat1, double isat2) {
    if (((k == nullptr || field == nullptr) && count != 0) ||
        (sq1 == nullptr && sq2 != nullptr)) {
        return NLSE_CPU_BAD_ARGUMENT;
    } else {
        Job<T *, const T *, const T *, const T *, const T *, bool, Scalars<T>> job{
            table<T>().slope,
            {k, field, sq1, sq2, potential, complex_potential != 0,
             at_width<T>(0, alpha, g11, isat1, g12, isat2)},
            count, grain(NLSE_CPU_GRAIN_SLOPE)};
        return run(job);
    }
}

template <class T>
int apply_propagator(T *field, const T *propagator, std::size_t count) {
    if ((field == nullptr || propagator == nullptr) && count != 0) {
        return NLSE_CPU_BAD_ARGUMENT;
    } else {
        Job<T *, const T *> job{table<T>().propagate, {field, propagator}, count,
                                grain(NLSE_CPU_GRAIN_PROPAGATOR)};
        return run(job);
    }
}

// The rows [start, stop) of the increment grid. The product is written on the
// parts: std::complex's NaN handling blocks vectorization.
void increment_rows(float *grid, const double *rows, const double *columns,
                    const double *offsets, std::size_t n_columns,
                    std::size_t start, std::size_t stop) {
    for (std::size_t y = start; y < stop; ++y) {
        float *out = grid + 2 * y * n_columns;
        const double row_re = rows[2 * y];
        const double row_im = rows[2 * y + 1];
        for (std::size_t x = 0; x < n_columns; ++x) {
            const double re = row_re + offsets[2 * x];
            const double im = row_im + offsets[2 * x + 1];
            const double col_re = columns[2 * x];
            const double col_im = columns[2 * x + 1];
            out[2 * x] = static_cast<float>(re * col_re - im * col_im);
            out[2 * x + 1] = static_cast<float>(re * col_im + im * col_re);
        }
    }
}

int increment_grid(float *grid, const double *rows, const double *columns,
                   const double *offsets, std::size_t n_rows,
                   std::size_t n_columns) {
    if ((grid == nullptr || rows == nullptr || columns == nullptr ||
         offsets == nullptr) &&
        n_rows * n_columns != 0) {
        return NLSE_CPU_BAD_ARGUMENT;
    } else {
        const std::size_t rows_per_task = std::max<std::size_t>(
            1, SPAN / std::max<std::size_t>(1, n_columns));
        Job<float *, const double *, const double *, const double *, std::size_t>
            job{increment_rows,
                {grid, rows, columns, offsets, n_columns},
                n_rows,
                rows_per_task};
        return run(job);
    }
}

template <class T>
void copy_elements(T *out, const T *in, std::size_t start, std::size_t stop) {
    std::memcpy(out + 2 * start, in + 2 * start, 2 * (stop - start) * sizeof(T));
}

// field *= multiplier over [start, stop) of a batch of members of `period`
// elements, each multiplied by the same `period` values.
template <class T>
void multiply_members(T *field, const T *multiplier, std::size_t period,
                      std::size_t start, std::size_t stop) {
    while (start < stop) {
        const std::size_t base = start - start % period;
        const std::size_t end = std::min(stop, base + period);
        table<T>().propagate(field + 2 * base, multiplier, start - base, end - base);
        start = end;
    }
}

// The unblocked complex64 step's linear part: B = A, B = IFFT(M FFT(B)), A += B.
template <class T>
int linear_increment(T *field, T *scratch, const T *multiplier, std::size_t count,
                     std::size_t period, nlse_cpu_fft_plan *forward,
                     nlse_cpu_fft_plan *inverse) {
    if (field == nullptr || scratch == nullptr || multiplier == nullptr ||
        forward == nullptr || inverse == nullptr || period == 0 || count % period != 0) {
        return NLSE_CPU_BAD_ARGUMENT;
    } else {
        Job<T *, const T *> copy{copy_elements<T>, {scratch, field}, count,
                                 grain(NLSE_CPU_GRAIN_AXPY)};
        Job<T *, const T *, std::size_t> multiply{
            multiply_members<T>, {scratch, multiplier, period}, count,
            grain(NLSE_CPU_GRAIN_PROPAGATOR)};
        Job<T *, const T *, T, const T *> add{
            table<T>().axpy, {field, field, static_cast<T>(INCREMENT_WEIGHT), scratch},
            count, grain(NLSE_CPU_GRAIN_AXPY)};
        int status = run(copy);
        if (status != NLSE_CPU_OK) {
            return status;
        } else if (nlse_cpu_fft_execute(forward, scratch) != NLSE_CPU_FFT_OK) {
            return NLSE_CPU_TRANSFORM_FAILED;
        } else if ((status = run(multiply)) != NLSE_CPU_OK) {
            return status;
        } else if (nlse_cpu_fft_execute(inverse, scratch) != NLSE_CPU_FFT_OK) {
            return NLSE_CPU_TRANSFORM_FAILED;
        } else {
            return run(add);
        }
    }
}

// One task of intensity_moments: a block of one member's elements, task
// offset + index of the call, its partial moments at partials +
// NLSE_CPU_MOMENTS * index, in double.
template <class T>
struct MomentsJob {
    static constexpr std::size_t COLUMNS = NLSE_CPU_MOMENTS, PEAK = NLSE_CPU_MOMENT_PEAK;
    const T *field;
    const T *first;
    const T *second;
    const double *isat;
    std::size_t size;        // elements per member
    std::size_t blocks = 1;  // tasks per member
    std::size_t offset = 0;  // the round's first task
    double *partials = nullptr;
};

template <class T>
void moments_block(void *context, std::size_t index) {
    const MomentsJob<T> &job = *static_cast<const MomentsJob<T> *>(context);
    std::size_t task = job.offset + index;
    std::size_t member = task / job.blocks;
    std::size_t start = member * job.size + (task % job.blocks) * MOMENTS_GRAIN;
    std::size_t stop = std::min(start + MOMENTS_GRAIN, (member + 1) * job.size);
    double inverse = job.isat == nullptr ? 0.0 : 1.0 / job.isat[member];
    double sum = 0.0, peak = 0.0, first = 0.0, second = 0.0, saturated = 0.0;
    for (std::size_t i = start; i < stop; ++i) {
        T re = job.field[2 * i], im = job.field[2 * i + 1];
        // Squared in double: a float32 |A|^2 under- or overflows where |A| does not.
        double w = static_cast<double>(re) * re + static_cast<double>(im) * im;
        sum += w;
        // NaN wins, as numpy's max lets it.
        peak = (w > peak || w != w) ? w : peak;
        first += job.first == nullptr ? 0.0 : w * job.first[i];
        second += job.second == nullptr ? 0.0 : w * job.second[i];
        saturated += w * w / (1.0 + w * inverse);
    }
    double *out = job.partials + NLSE_CPU_MOMENTS * index;
    out[NLSE_CPU_MOMENT_SUM] = sum;
    out[NLSE_CPU_MOMENT_PEAK] = peak;
    out[NLSE_CPU_MOMENT_FIRST] = first;
    out[NLSE_CPU_MOMENT_SECOND] = second;
    out[NLSE_CPU_MOMENT_SATURATED] = saturated;
}

// The larger of two peaks; NaN wins, as numpy's max lets it.
double larger(double peak, double seen) {
    return (seen > peak || seen != seen) ? seen : peak;
}

// A round's `count` partials of Job::COLUMNS doubles, tasks offset on, folded in
// order into their members' rows: the peak of column Job::PEAK, the others' sum.
template <class Job>
void fold_round(const Job &job, std::size_t count, double *rows) {
    for (std::size_t index = 0; index < count; ++index) {
        const double *part = job.partials + Job::COLUMNS * index;
        double *out = rows + Job::COLUMNS * ((job.offset + index) / job.blocks);
        for (std::size_t k = 0; k < Job::COLUMNS; ++k) {
            out[k] = k == Job::PEAK ? larger(out[k], part[k]) : out[k] + part[k];
        }
    }
}

// The tasks of `members` members, MOMENTS_ROUND at a time, folded into a row each.
template <class Job>
int reduce_members(Job &job, pool::Task block, std::size_t members, double *rows) {
    double partials[Job::COLUMNS * MOMENTS_ROUND];
    job.partials = partials;
    job.blocks = std::max<std::size_t>(tasks(job.size, MOMENTS_GRAIN), 1);
    std::fill(rows, rows + Job::COLUMNS * members, 0.0);
    std::size_t total = job.size == 0 ? 0 : members * job.blocks;
    for (job.offset = 0; job.offset < total; job.offset += MOMENTS_ROUND) {
        std::size_t count = std::min(MOMENTS_ROUND, total - job.offset);
        if (pool::parallel_for(count, block, &job) != 0) {
            return NLSE_CPU_NO_THREADS;
        } else {
            fold_round(job, count, rows);
        }
    }
    return NLSE_CPU_OK;
}

// Whether `members` members of `size` complex T, and their moments, fit in
// memory: sizes past it are no arrays' and would overflow the indices.
template <class T>
bool moments_fit(std::size_t members, std::size_t size) {
    constexpr std::size_t most = std::numeric_limits<std::size_t>::max();
    return members <= most / (NLSE_CPU_MOMENTS * sizeof(double)) &&
           (size == 0 || members <= most / (2 * sizeof(T)) / size);
}

template <class T>
int intensity_moments(const T *field, const T *first, const T *second,
                      const double *isat, std::size_t members, std::size_t size,
                      double *moments) {
    if ((field == nullptr && members * size != 0) ||
        (moments == nullptr && members != 0) || !moments_fit<T>(members, size)) {
        return NLSE_CPU_BAD_ARGUMENT;
    } else {
        MomentsJob<T> job{field, first, second, isat, size};
        return reduce_members(job, moments_block<T>, members, moments);
    }
}

// One task of pair_peak: a block of one member's points, as MomentsJob's.
template <class T>
struct PairJob {
    static constexpr std::size_t COLUMNS = 1, PEAK = 0;
    const T *field;
    const double *terms;
    std::size_t set_step;    // points of terms from a member's to the next's
    std::size_t point_step;  // and from a point's to the next's: 0 or 1
    std::size_t size;        // points per member
    std::size_t blocks = 1;
    std::size_t offset = 0;
    double *partials = nullptr;
};

// |A|^2 of an element, in double.
template <class T>
double intensity(const T *element) {
    return static_cast<double>(element[0]) * element[0] +
           static_cast<double>(element[1]) * element[1];
}

template <class T>
void pair_peak_block(void *context, std::size_t index) {
    const PairJob<T> &job = *static_cast<const PairJob<T> *>(context);
    std::size_t task = job.offset + index;
    std::size_t member = task / job.blocks;
    std::size_t start = (task % job.blocks) * MOMENTS_GRAIN;
    std::size_t stop = std::min(start + MOMENTS_GRAIN, job.size);
    const T *first = job.field + 4 * member * job.size;
    const T *second = first + 2 * job.size;
    const double *set = job.terms + NLSE_CPU_PAIR_TERMS * member * job.set_step;
    double peak = 0.0;
    for (std::size_t i = start; i < stop; ++i) {
        const double *t = set + NLSE_CPU_PAIR_TERMS * i * job.point_step;
        double i1 = intensity(first + 2 * i), i2 = intensity(second + 2 * i);
        double rate = std::max(t[0] * i1 + t[1] * i2, t[2] * i1 + t[3] * i2);
        peak = larger(peak, rate / (1.0 + t[4] * t[4] * i1 + t[5] * t[5] * i2));
    }
    job.partials[index] = peak;
}

template <class T>
int pair_peak(const T *field, const double *terms, std::size_t sets, std::size_t points,
              std::size_t members, std::size_t size, double *peaks) {
    if ((field == nullptr && members * size != 0) ||
        ((terms == nullptr || peaks == nullptr) && members != 0) ||
        (sets != 1 && sets != members) || (points != 1 && points != size) ||
        !moments_fit<T>(members, size)) {
        return NLSE_CPU_BAD_ARGUMENT;
    } else {
        PairJob<T> job{field, terms, sets == 1 ? 0 : points, points == 1 ? 0u : 1u, size};
        return reduce_members(job, pair_peak_block<T>, members, peaks);
    }
}

// The largest |A|^2 the tasks read, merged as each one ends, in float: the
// GPU kernels' float32 peak. NaN wins.
struct Peak {
    std::atomic<float> value{0.0f};

    void raise(float seen) {
        float held = value.load(std::memory_order_relaxed);
        while ((seen > held || (seen != seen && held == held)) &&
               !value.compare_exchange_weak(held, seen)) {
            // held is reloaded by the failed exchange
        }
    }
};

// The ISA's chi kernel (Table::chi), chosen once a call as the others are.
template <class T>
using ChiKernel = float (*)(T *field, const T *potential, bool complex_potential,
                            Chi<T> chi, std::size_t start, std::size_t stop);

// One task of chi_medium: the ISA's kernel on its elements, in place, its
// largest |A|^2 raising the peak.
template <class T>
void chi_span(ChiKernel<T> kernel, T *field, const T *potential, bool complex_potential,
              Chi<T> chi, Peak *peak, std::size_t start, std::size_t stop) {
    peak->raise(kernel(field, potential, complex_potential, chi, start, stop));
}

template <class T>
int chi_medium(T *field, const T *potential, int complex_potential, std::size_t count,
               double dz, const T *values, std::size_t points, double offset,
               double step, double below_re, double below_im, float *peak) {
    if ((field == nullptr && count != 0) || values == nullptr || points < 2 ||
        points > static_cast<std::size_t>(std::numeric_limits<int>::max()) ||
        !(step > 0.0) || peak == nullptr) {
        return NLSE_CPU_BAD_ARGUMENT;
    } else {
        Chi<T> chi{values,
                   points,
                   static_cast<T>(offset),
                   static_cast<T>(step),
                   static_cast<T>(below_re),
                   static_cast<T>(below_im),
                   static_cast<T>(dz)};
        Peak largest;
        largest.value.store(*peak);
        Job<ChiKernel<T>, T *, const T *, bool, Chi<T>, Peak *> job{
            chi_span<T>,
            {table<T>().chi, field, potential, complex_potential != 0, chi, &largest},
            count, SPAN};
        int status = run(job);
        *peak = largest.value.load();
        return status;
    }
}

// The FMA probe's block `index`: PROBE_FLOATS chains of `reps` FMAs.
struct Probe {
    float *chains;
    std::size_t reps;
};

void probe_block(void *context, std::size_t index) {
    const Probe &probe = *static_cast<const Probe *>(context);
    active.load(std::memory_order_relaxed)
        ->fma_probe(probe.chains + index * PROBE_FLOATS, probe.reps);
}

}  // namespace

template <class T>
const Table<T> &table() {
    const Isa *isa = active.load(std::memory_order_relaxed);
    if constexpr (sizeof(T) == sizeof(float)) {
        return isa->c64;
    } else {
        return isa->c128;
    }
}
template const Table<float> &table<float>();
template const Table<double> &table<double>();

}  // namespace nlse::kernels

using namespace nlse::kernels;

extern "C" {

int nlse_cpu_threads(void) { return nlse::pool::threads(); }
int nlse_cpu_set_threads(int threads) { return nlse::pool::set_threads(threads); }
size_t nlse_cpu_span(void) { return SPAN; }
double nlse_cpu_loss_solved_limit(void) { return LOSS_SOLVED_LIMIT; }

size_t nlse_cpu_grain(int kernel) {
    if (kernel >= 0 && kernel < NLSE_CPU_GRAINS) {
        return grain(kernel);
    } else {
        return 0;
    }
}

int nlse_cpu_set_grain(int kernel, size_t elements) {
    if (kernel >= 0 && kernel < NLSE_CPU_GRAINS && elements != 0) {
        grains[kernel].elements.store(elements);
        return 0;
    } else {
        return -1;
    }
}

const char *nlse_cpu_isa(void) { return active.load()->name; }

int nlse_cpu_set_isa(const char *name) {
    for (const Choice &choice : CHOICES) {
        if (name != nullptr && std::strcmp(choice.isa->name, name) == 0 &&
            choice.supported()) {
            active.store(choice.isa);
            return 0;
        }
    }
    return -1;
}

int nlse_cpu_square_mod_nl_prop_c64(float *field, size_t count, double dz,
                                    double alpha, double g, double isat) {
    return square_mod_nl_prop(field, count, dz, alpha, g, isat);
}
int nlse_cpu_square_mod_nl_prop_c128(double *field, size_t count, double dz,
                                     double alpha, double g, double isat) {
    return square_mod_nl_prop(field, count, dz, alpha, g, isat);
}
int nlse_cpu_square_mod_nl_prop_v_c64(float *field, const float *potential,
                                      int complex_potential, size_t count,
                                      double dz, double alpha, double g,
                                      double isat) {
    return square_mod_nl_prop_v(field, potential, complex_potential, count, dz,
                                alpha, g, isat);
}
int nlse_cpu_square_mod_nl_prop_v_c128(double *field, const double *potential,
                                       int complex_potential, size_t count,
                                       double dz, double alpha, double g,
                                       double isat) {
    return square_mod_nl_prop_v(field, potential, complex_potential, count, dz,
                                alpha, g, isat);
}
int nlse_cpu_chi_medium_c64(float *field, const float *potential,
                            int complex_potential, size_t count, double dz,
                            const float *table, size_t points, double offset,
                            double step, double below_re, double below_im,
                            float *peak) {
    return chi_medium(field, potential, complex_potential, count, dz, table, points,
                      offset, step, below_re, below_im, peak);
}
int nlse_cpu_chi_medium_c128(double *field, const double *potential,
                             int complex_potential, size_t count, double dz,
                             const double *table, size_t points, double offset,
                             double step, double below_re, double below_im,
                             float *peak) {
    return chi_medium(field, potential, complex_potential, count, dz, table, points,
                      offset, step, below_re, below_im, peak);
}
int nlse_cpu_nl_prop_c64(float *field, const float *sq, const float *potential,
                         int complex_potential, size_t count, double dz,
                         double alpha, double g, double isat) {
    return nl_prop(field, sq, potential, complex_potential, count, dz, alpha, g, isat);
}
int nlse_cpu_nl_prop_c128(double *field, const double *sq, const double *potential,
                          int complex_potential, size_t count, double dz,
                          double alpha, double g, double isat) {
    return nl_prop(field, sq, potential, complex_potential, count, dz, alpha, g, isat);
}
int nlse_cpu_nl_prop_c_c64(float *field, const float *sq1, const float *sq2,
                           const float *potential, int complex_potential,
                           size_t count, double dz, double alpha, double g11,
                           double g12, double isat1, double isat2,
                           double alpha2) {
    return nl_prop_c(field, sq1, sq2, potential, complex_potential, count, dz, alpha,
                     g11, g12, isat1, isat2, alpha2);
}
int nlse_cpu_nl_prop_c_c128(double *field, const double *sq1, const double *sq2,
                            const double *potential, int complex_potential,
                            size_t count, double dz, double alpha, double g11,
                            double g12, double isat1, double isat2,
                            double alpha2) {
    return nl_prop_c(field, sq1, sq2, potential, complex_potential, count, dz, alpha,
                     g11, g12, isat1, isat2, alpha2);
}
int nlse_cpu_grid_nl_prop_c64(float *field, const float *sq1, const float *sq2,
                              const float *potential, int complex_potential,
                              size_t count, double dz, const float *alpha,
                              const float *g11, const float *g12, const float *isat1,
                              const float *isat2, const float *alpha2) {
    return grid_nl_prop(field, sq1, sq2, potential, complex_potential, count, dz,
                        Medium<float>{alpha, g11, isat1, g12, isat2, alpha2});
}
int nlse_cpu_grid_nl_prop_c128(double *field, const double *sq1, const double *sq2,
                               const double *potential, int complex_potential,
                               size_t count, double dz, const double *alpha,
                               const double *g11, const double *g12,
                               const double *isat1, const double *isat2,
                               const double *alpha2) {
    return grid_nl_prop(field, sq1, sq2, potential, complex_potential, count, dz,
                        Medium<double>{alpha, g11, isat1, g12, isat2, alpha2});
}
int nlse_cpu_grid_rk4_nl_rhs_c64(float *k, const float *field, const float *sq1,
                                 const float *sq2, const float *potential,
                                 int complex_potential, size_t count,
                                 const float *alpha, const float *g11,
                                 const float *g12, const float *isat1,
                                 const float *isat2) {
    return grid_rk4_nl_rhs(k, field, sq1, sq2, potential, complex_potential, count,
                           Medium<float>{alpha, g11, isat1, g12, isat2, nullptr});
}
int nlse_cpu_grid_rk4_nl_rhs_c128(double *k, const double *field, const double *sq1,
                                  const double *sq2, const double *potential,
                                  int complex_potential, size_t count,
                                  const double *alpha, const double *g11,
                                  const double *g12, const double *isat1,
                                  const double *isat2) {
    return grid_rk4_nl_rhs(k, field, sq1, sq2, potential, complex_potential, count,
                           Medium<double>{alpha, g11, isat1, g12, isat2, nullptr});
}
int nlse_cpu_square_mod_c64(const float *field, float *sq, size_t count) {
    return square_mod(field, sq, count);
}
int nlse_cpu_square_mod_c128(const double *field, double *sq, size_t count) {
    return square_mod(field, sq, count);
}
int nlse_cpu_rabi_coupling_c64(float *a1, float *a2, size_t count, double dz,
                               double omega) {
    return rabi_coupling(a1, a2, count, dz, omega);
}
int nlse_cpu_rabi_coupling_c128(double *a1, double *a2, size_t count, double dz,
                                double omega) {
    return rabi_coupling(a1, a2, count, dz, omega);
}
int nlse_cpu_reservoir_step_c64(float *a1, float *a2, float *reservoir, size_t count,
                                double amplitude, double decay, double gain,
                                double phase_n, double phase_i) {
    return reservoir_step(a1, a2, reservoir, count, amplitude, decay, gain, phase_n,
                          phase_i);
}
int nlse_cpu_reservoir_step_c128(double *a1, double *a2, double *reservoir,
                                 size_t count, double amplitude, double decay,
                                 double gain, double phase_n, double phase_i) {
    return reservoir_step(a1, a2, reservoir, count, amplitude, decay, gain, phase_n,
                          phase_i);
}
int nlse_cpu_rk4_axpy_c64(float *out, const float *a, double c, const float *k,
                          size_t count) {
    return rk4_axpy(out, a, c, k, count);
}
int nlse_cpu_rk4_axpy_c128(double *out, const double *a, double c, const double *k,
                           size_t count) {
    return rk4_axpy(out, a, c, k, count);
}
int nlse_cpu_rk4_nl_rhs_c64(float *k, const float *field, const float *sq1,
                            const float *sq2, const float *potential,
                            int complex_potential, size_t count, double alpha,
                            double g11, double g12, double isat1, double isat2) {
    return rk4_nl_rhs(k, field, sq1, sq2, potential, complex_potential, count, alpha,
                      g11, g12, isat1, isat2);
}
int nlse_cpu_rk4_nl_rhs_c128(double *k, const double *field, const double *sq1,
                             const double *sq2, const double *potential,
                             int complex_potential, size_t count, double alpha,
                             double g11, double g12, double isat1, double isat2) {
    return rk4_nl_rhs(k, field, sq1, sq2, potential, complex_potential, count, alpha,
                      g11, g12, isat1, isat2);
}
int nlse_cpu_apply_propagator_c64(float *field, const float *propagator,
                                  size_t count) {
    return apply_propagator(field, propagator, count);
}
int nlse_cpu_apply_propagator_c128(double *field, const double *propagator,
                                   size_t count) {
    return apply_propagator(field, propagator, count);
}

int nlse_cpu_increment_grid_c64(float *grid, const double *rows,
                                const double *columns, const double *offsets,
                                size_t n_rows, size_t n_columns) {
    return increment_grid(grid, rows, columns, offsets, n_rows, n_columns);
}

int nlse_cpu_linear_increment_c64(float *field, float *scratch, const float *multiplier,
                                  size_t count, size_t period,
                                  nlse_cpu_fft_plan *forward, nlse_cpu_fft_plan *inverse) {
    return linear_increment(field, scratch, multiplier, count, period, forward, inverse);
}

int nlse_cpu_intensity_moments_c64(const float *field, const float *first,
                                   const float *second, const double *isat,
                                   size_t members, size_t size, double *moments) {
    return intensity_moments(field, first, second, isat, members, size, moments);
}
int nlse_cpu_intensity_moments_c128(const double *field, const double *first,
                                    const double *second, const double *isat,
                                    size_t members, size_t size, double *moments) {
    return intensity_moments(field, first, second, isat, members, size, moments);
}

int nlse_cpu_pair_peak_c64(const float *field, const double *terms, size_t sets,
                           size_t points, size_t members, size_t size, double *peaks) {
    return pair_peak(field, terms, sets, points, members, size, peaks);
}
int nlse_cpu_pair_peak_c128(const double *field, const double *terms, size_t sets,
                            size_t points, size_t members, size_t size, double *peaks) {
    return pair_peak(field, terms, sets, points, members, size, peaks);
}

int nlse_cpu_fma_probe(float *chains, size_t count, size_t reps) {
    if (chains == nullptr && count != 0) {
        return NLSE_CPU_BAD_ARGUMENT;
    } else {
        Probe probe{chains, reps};
        return status(nlse::pool::parallel_for(count / PROBE_FLOATS, probe_block, &probe));
    }
}

size_t nlse_cpu_fma_probe_floats(void) { return PROBE_FLOATS; }

}  // extern "C"
