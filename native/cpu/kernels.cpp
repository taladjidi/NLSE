// The exported kernels of include/nlse_cpu.h: the ISA chosen at load, the
// field cut into tasks on the pool.
#include <algorithm>
#include <atomic>
#include <cstring>

#include "kernels.h"
#include "nlse_cpu.h"
#include "pool.h"

namespace nlse::kernels {
namespace {

// Elements per task of apply_propagator, which streams memory: the best is the
// machine's (SPAN on a Zen 2, 4 SPANs on an M3 Max), so cpu.py measures it.
std::atomic<std::size_t> propagate_grain{SPAN};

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

template <class T>
Scalars<T> at_width(double dz, double alpha, double g, double isat) {
    return {static_cast<T>(dz), static_cast<T>(alpha), static_cast<T>(g),
            static_cast<T>(isat)};
}

template <class T>
struct Job {
    const Table<T> *table;
    T *field;
    const T *other;  // the potential or the propagator, or null
    bool complex_potential;
    std::size_t count;
    std::size_t grain;  // elements per task
    Scalars<T> scalars;
};

template <class T>
void nonlinear_task(void *context, std::size_t span) {
    const Job<T> &job = *static_cast<const Job<T> *>(context);
    std::size_t start = span * job.grain;
    std::size_t stop = std::min(start + job.grain, job.count);
    job.table->nonlinear(job.field, start, stop, job.scalars);
}

template <class T>
void nonlinear_v_task(void *context, std::size_t span) {
    const Job<T> &job = *static_cast<const Job<T> *>(context);
    std::size_t start = span * job.grain;
    std::size_t stop = std::min(start + job.grain, job.count);
    job.table->nonlinear_v(job.field, job.other, job.complex_potential, start,
                           stop, job.scalars);
}

template <class T>
void propagate_task(void *context, std::size_t span) {
    const Job<T> &job = *static_cast<const Job<T> *>(context);
    std::size_t start = span * job.grain;
    std::size_t stop = std::min(start + job.grain, job.count);
    job.table->propagate(job.field, job.other, start, stop);
}

// count / grain rounded up, for any grain >= 1 without overflow.
std::size_t tasks(std::size_t count, std::size_t grain) {
    return count / grain + (count % grain != 0);
}

int status(int pool_status) {
    return pool_status == 0 ? NLSE_CPU_OK : NLSE_CPU_NO_THREADS;
}

template <class T>
int square_mod_nl_prop(T *field, std::size_t count, double dz, double alpha,
                       double g, double isat) {
    if (field == nullptr && count != 0) {
        return NLSE_CPU_BAD_ARGUMENT;
    } else {
        Job<T> job{&table<T>(), field, nullptr, false, count, SPAN,
                   at_width<T>(dz, alpha, g, isat)};
        return status(
            pool::parallel_for(tasks(count, SPAN), nonlinear_task<T>, &job));
    }
}

template <class T>
int square_mod_nl_prop_v(T *field, const T *potential, int complex_potential,
                         std::size_t count, double dz, double alpha, double g,
                         double isat) {
    if ((field == nullptr || potential == nullptr) && count != 0) {
        return NLSE_CPU_BAD_ARGUMENT;
    } else {
        Job<T> job{&table<T>(), field, potential, complex_potential != 0, count,
                   SPAN, at_width<T>(dz, alpha, g, isat)};
        return status(
            pool::parallel_for(tasks(count, SPAN), nonlinear_v_task<T>, &job));
    }
}

template <class T>
int square_mod_nl_prop_span(T *field, std::size_t start, std::size_t stop,
                            double dz, double alpha, double g, double isat) {
    if (start > stop || (field == nullptr && start != stop)) {
        return NLSE_CPU_BAD_ARGUMENT;
    } else {
        table<T>().nonlinear(field, start, stop, at_width<T>(dz, alpha, g, isat));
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
        table<T>().nonlinear_v(field, potential, complex_potential != 0, start, stop,
                               at_width<T>(dz, alpha, g, isat));
        return NLSE_CPU_OK;
    }
}

template <class T>
int apply_propagator(T *field, const T *propagator, std::size_t count) {
    if ((field == nullptr || propagator == nullptr) && count != 0) {
        return NLSE_CPU_BAD_ARGUMENT;
    } else {
        std::size_t grain = propagate_grain.load(std::memory_order_relaxed);
        Job<T> job{&table<T>(), field, propagator, false, count, grain, {}};
        return status(
            pool::parallel_for(tasks(count, grain), propagate_task<T>, &job));
    }
}

}  // namespace
}  // namespace nlse::kernels

using namespace nlse::kernels;

extern "C" {

int nlse_cpu_threads(void) { return nlse::pool::threads(); }
int nlse_cpu_set_threads(int threads) { return nlse::pool::set_threads(threads); }
size_t nlse_cpu_span(void) { return SPAN; }
size_t nlse_cpu_propagate_grain(void) { return propagate_grain.load(); }

int nlse_cpu_set_propagate_grain(size_t elements) {
    if (elements == 0) {
        return -1;
    } else {
        propagate_grain.store(elements);
        return 0;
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
int nlse_cpu_apply_propagator_c64(float *field, const float *propagator,
                                  size_t count) {
    return apply_propagator(field, propagator, count);
}
int nlse_cpu_apply_propagator_c128(double *field, const double *propagator,
                                   size_t count) {
    return apply_propagator(field, propagator, count);
}

}  // extern "C"
