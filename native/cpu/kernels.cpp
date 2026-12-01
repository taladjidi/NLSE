// The exported kernels of include/nlse_cpu.h: the ISA chosen at load, the
// field cut into tasks on the pool.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <limits>
#include <tuple>
#include <utility>
#include <vector>

#include "kernels.h"
#include "nlse_cpu.h"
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

#if defined(__x86_64__)
// libgcc's and compiler-rt's checks count AVX only where the OS saves it.
bool has_avx2_fma() {
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
}
bool has_sse41() { return __builtin_cpu_supports("sse4.1"); }

struct Choice {
    const Isa *isa;
    bool (*supported)();
};
// Best first.
const Choice CHOICES[] = {
    {&avx2::isa, has_avx2_fma}, {&sse41::isa, has_sse41}, {&scalar::isa, always}};
#else
struct Choice {
    const Isa *isa;
    bool (*supported)();
};
const Choice CHOICES[] = {{&neon::isa, always}, {&scalar::isa, always}};
#endif

const Isa *best() {
    for (const Choice &choice : CHOICES) {
        if (choice.supported()) {
            return choice.isa;
        } else {
            continue;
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
              double g11, double g12, double isat1, double isat2) {
    if ((field == nullptr || sq1 == nullptr || sq2 == nullptr) && count != 0) {
        return NLSE_CPU_BAD_ARGUMENT;
    } else {
        Job<T *, const T *, const T *, const T *, bool, Scalars<T>> job{
            table<T>().step_coupled,
            {field, sq1, sq2, potential, complex_potential != 0,
             at_width<T>(dz, alpha, g11, isat1, g12, isat2)},
            count, SPAN};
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

// One task of intensity_moments: a block of one member's elements, its
// partial moments at partials + NLSE_CPU_MOMENTS * index, in double.
template <class T>
struct MomentsJob {
    const T *field;
    const T *first;
    const T *second;
    const double *isat;
    std::size_t size;    // elements per member
    std::size_t blocks;  // tasks per member
    double *partials;
};

template <class T>
void moments_block(void *context, std::size_t index) {
    const MomentsJob<T> &job = *static_cast<const MomentsJob<T> *>(context);
    std::size_t member = index / job.blocks;
    std::size_t start = member * job.size + (index % job.blocks) * MOMENTS_GRAIN;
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

// Each member's blocks folded in order into moments: the sum of the block
// sums, the peak of their peaks.
void fold_moments(const std::vector<double> &partials, std::size_t members,
                  std::size_t blocks, double *moments) {
    for (std::size_t member = 0; member < members; ++member) {
        double *out = moments + NLSE_CPU_MOMENTS * member;
        std::fill(out, out + NLSE_CPU_MOMENTS, 0.0);
        for (std::size_t block = 0; block < blocks; ++block) {
            const double *part =
                partials.data() + NLSE_CPU_MOMENTS * (member * blocks + block);
            for (std::size_t k = 0; k < NLSE_CPU_MOMENTS; ++k) {
                out[k] = k == NLSE_CPU_MOMENT_PEAK
                             ? ((part[k] > out[k] || part[k] != part[k]) ? part[k] : out[k])
                             : out[k] + part[k];
            }
        }
    }
}

template <class T>
int intensity_moments(const T *field, const T *first, const T *second,
                      const double *isat, std::size_t members, std::size_t size,
                      double *moments) {
    if ((field == nullptr && members * size != 0) ||
        (moments == nullptr && members != 0)) {
        return NLSE_CPU_BAD_ARGUMENT;
    } else {
        std::size_t blocks = std::max<std::size_t>(tasks(size, MOMENTS_GRAIN), 1);
        std::vector<double> partials(NLSE_CPU_MOMENTS * members * blocks, 0.0);
        MomentsJob<T> job{field, first, second, isat, size, blocks, partials.data()};
        int pool_status = size == 0 ? 0
                                    : pool::parallel_for(members * blocks,
                                                         moments_block<T>, &job);
        if (pool_status != 0) {
            return NLSE_CPU_NO_THREADS;
        } else {
            fold_moments(partials, members, blocks, moments);
            return NLSE_CPU_OK;
        }
    }
}

// The chi(I) table of nlse_cpu_chi_medium_*, as nlse_cpu.h describes it, at
// the field's width T.
template <class T>
struct ChiTable {
    const T *values;  // (re, im) of k/2 chi at each node
    std::size_t points;
    double offset;    // node coordinate of |A|^2 = 1
    double step;      // ln I from one node to the next
    double below_re;  // k/2 chi(0) - values[0]: the rise of the line below
    double below_im;
};

// ds/dz and dphi/dz, s = ln |A|^2 and phi the phase.
struct Rate {
    double s;
    double phase;
};

// The largest |A|^2 the tasks read, merged as each one ends, in float: the
// GPU kernels' 32-bit atomic max (shared_source/chi_medium.h). NaN wins.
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

// The rates at node coordinate u, potential (vr, vi) added: linear between
// nodes, the last node above them, and below the first the line in I to
// chi(0), I / I_min = exp(u step). NaN takes that branch and stays NaN.
template <class T>
Rate chi_rate(const ChiTable<T> &chi, double u, double vr, double vi) {
    double last = static_cast<double>(chi.points - 1);
    double re = 0.0;
    double im = 0.0;
    if (u >= 0.0 && u < last) {
        auto node = static_cast<std::size_t>(u);
        double frac = u - static_cast<double>(node);
        const T *at = chi.values + 2 * node;
        re = at[0] + frac * (at[2] - at[0]);
        im = at[1] + frac * (at[3] - at[1]);
    } else if (u >= last) {
        re = chi.values[2 * (chi.points - 1)];
        im = chi.values[2 * (chi.points - 1) + 1];
    } else {
        double fall = 1.0 - std::exp(u * chi.step);
        re = chi.values[0] + fall * chi.below_re;
        im = chi.values[1] + fall * chi.below_im;
    }
    return {-2.0 * (im + vi), re + vr};
}

// One task of chi_medium: RK4 in s = ln |A|^2, exact for a constant chi,
// then the field scaled once by exp(ds / 2 + i dphi). In double at either width.
template <class T>
void chi_span(T *field, const T *potential, bool complex_potential, double dz,
              ChiTable<T> chi, Peak *peak, std::size_t start, std::size_t stop) {
    double inverse = 1.0 / chi.step;
    double largest = 0.0;
    for (std::size_t i = start; i < stop; ++i) {
        double re = field[2 * i];
        double im = field[2 * i + 1];
        double sq = re * re + im * im;
        largest = (sq > largest || sq != sq) ? sq : largest;
        double vr = 0.0;
        double vi = 0.0;
        if (potential == nullptr) {
            // no potential
        } else if (complex_potential) {
            vr = potential[2 * i];
            vi = potential[2 * i + 1];
        } else {
            vr = potential[i];
        }
        // A zero pixel reads chi(0) and stays zero.
        double u = std::log(std::max(sq, std::numeric_limits<double>::min())) * inverse +
                   chi.offset;
        Rate k1 = chi_rate(chi, u, vr, vi);
        Rate k2 = chi_rate(chi, u + 0.5 * dz * k1.s * inverse, vr, vi);
        Rate k3 = chi_rate(chi, u + 0.5 * dz * k2.s * inverse, vr, vi);
        Rate k4 = chi_rate(chi, u + dz * k3.s * inverse, vr, vi);
        double ds = dz / 6.0 * (k1.s + 2.0 * (k2.s + k3.s) + k4.s);
        double phase = dz / 6.0 * (k1.phase + 2.0 * (k2.phase + k3.phase) + k4.phase);
        double gain = std::exp(0.5 * ds);
        double cos_phase = std::cos(phase);
        double sin_phase = std::sin(phase);
        field[2 * i] = static_cast<T>(gain * (re * cos_phase - im * sin_phase));
        field[2 * i + 1] = static_cast<T>(gain * (re * sin_phase + im * cos_phase));
    }
    peak->raise(static_cast<float>(largest));
}

template <class T>
int chi_medium(T *field, const T *potential, int complex_potential, std::size_t count,
               double dz, const T *values, std::size_t points, double offset,
               double step, double below_re, double below_im, float *peak) {
    if ((field == nullptr && count != 0) || values == nullptr || points < 2 ||
        !(step > 0.0) || peak == nullptr) {
        return NLSE_CPU_BAD_ARGUMENT;
    } else {
        Peak largest;
        largest.value.store(*peak);
        Job<T *, const T *, bool, double, ChiTable<T>, Peak *> job{
            chi_span<T>,
            {field, potential, complex_potential != 0, dz,
             ChiTable<T>{values, points, offset, step, below_re, below_im}, &largest},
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
int nlse_cpu_loss_passes(void) { return LOSS_PASSES; }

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
        } else {
            continue;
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
                           double g12, double isat1, double isat2) {
    return nl_prop_c(field, sq1, sq2, potential, complex_potential, count, dz, alpha,
                     g11, g12, isat1, isat2);
}
int nlse_cpu_nl_prop_c_c128(double *field, const double *sq1, const double *sq2,
                            const double *potential, int complex_potential,
                            size_t count, double dz, double alpha, double g11,
                            double g12, double isat1, double isat2) {
    return nl_prop_c(field, sq1, sq2, potential, complex_potential, count, dz, alpha,
                     g11, g12, isat1, isat2);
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
