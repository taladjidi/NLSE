// The exported kernels of include/nlse_cpu.h: the ISA chosen at load, the
// field cut into tasks on the pool.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <limits>
#include <tuple>
#include <utility>

#include "kernels.h"
#include "nlse_cpu.h"
#include "pool.h"

namespace nlse::kernels {
namespace {

// Elements per task of a kernel that streams memory: the best is the
// machine's (SPAN on a Zen 2, 4 SPANs on an M3 Max for apply_propagator), so
// cpu.py measures it. One per NLSE_CPU_GRAIN_* id.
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

template <class T>
const Table<T> &table() {
    const Isa *isa = active.load(std::memory_order_relaxed);
    if constexpr (sizeof(T) == sizeof(float)) {
        return isa->c64;
    } else {
        return isa->c128;
    }
}

// One component's scalars leave the other's out: no interaction, no saturation.
template <class T>
Scalars<T> at_width(double dz, double alpha, double g, double isat, double g12 = 0,
                    double isat2 = std::numeric_limits<double>::infinity()) {
    return {static_cast<T>(dz),   static_cast<T>(alpha), static_cast<T>(g),
            static_cast<T>(isat), static_cast<T>(g12),   static_cast<T>(isat2)};
}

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
int square_mod_nl_prop_span(T *field, std::size_t start, std::size_t stop,
                            double dz, double alpha, double g, double isat) {
    if (start > stop || (field == nullptr && start != stop)) {
        return NLSE_CPU_BAD_ARGUMENT;
    } else {
        table<T>().step(field, nullptr, false, at_width<T>(dz, alpha, g, isat), start,
                        stop);
        return NLSE_CPU_OK;
    }
}

template <class T>
int square_mod_nl_prop_v_span(T *field, const T *potential, int complex_potential,
                              std::size_t start, std::size_t stop, double dz,
                              double alpha, double g, double isat) {
    if (start > stop || ((field == nullptr || potential == nullptr) && start != stop)) {
        return NLSE_CPU_BAD_ARGUMENT;
    } else {
        table<T>().step(field, potential, complex_potential != 0,
                        at_width<T>(dz, alpha, g, isat), start, stop);
        return NLSE_CPU_OK;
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

}  // namespace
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
int nlse_cpu_square_mod_nl_prop_span_c64(float *field, size_t start, size_t stop,
                                         double dz, double alpha, double g,
                                         double isat) {
    return square_mod_nl_prop_span(field, start, stop, dz, alpha, g, isat);
}
int nlse_cpu_square_mod_nl_prop_span_c128(double *field, size_t start,
                                          size_t stop, double dz, double alpha,
                                          double g, double isat) {
    return square_mod_nl_prop_span(field, start, stop, dz, alpha, g, isat);
}
int nlse_cpu_square_mod_nl_prop_v_span_c64(float *field, const float *potential,
                                           int complex_potential, size_t start,
                                           size_t stop, double dz, double alpha,
                                           double g, double isat) {
    return square_mod_nl_prop_v_span(field, potential, complex_potential, start,
                                     stop, dz, alpha, g, isat);
}
int nlse_cpu_square_mod_nl_prop_v_span_c128(double *field, const double *potential,
                                            int complex_potential, size_t start,
                                            size_t stop, double dz, double alpha,
                                            double g, double isat) {
    return square_mod_nl_prop_v_span(field, potential, complex_potential, start,
                                     stop, dz, alpha, g, isat);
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

}  // extern "C"
