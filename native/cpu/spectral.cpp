// The split step in the mixed domain (include/nlse_cpu_spectral.h): plans, and
// the passes of a run on the core's pool.
#include "spectral.h"

#include <atomic>
#include <bit>
#include <cmath>
#include <cstddef>
#include <new>
#include <numbers>

#if defined(__linux__)
#include <sys/mman.h>
#endif

#include "kernels.h"
#include "nlse_cpu.h"
#include "nlse_cpu_spectral.h"
#include "pool.h"

namespace {

using nlse::kernels::at_width;
using nlse::kernels::RowPass;
using nlse::kernels::Spectral;
using nlse::kernels::table;

// Bytes of a huge page of x86-64 Linux, on which the state is laid out: a
// column pass touches a page a row otherwise.
constexpr std::size_t ALIGNMENT = std::size_t{1} << 21;

// Cache lines between a row of the state and the next: rows a power of two
// apart fall in the same cache sets.
constexpr std::size_t PAD_LINES = 5;

// Rows j, and those each joins, one share of a row pass takes at once.
constexpr std::size_t TASK_ROWS = 4;

// The frequency of row b of a bit-reversed transform, in turns.
double turns(std::size_t b) {
    double sum = 0, weight = 0.5;
    for (; b != 0; b /= 2, weight /= 2) sum += static_cast<double>(b % 2) * weight;
    return sum;
}

template <class T>
void put_turn(T *re, T *im, double turn) {
    const double angle = -2 * std::numbers::pi * turn;
    *re = static_cast<T>(std::cos(angle));
    *im = static_cast<T>(std::sin(angle));
}

template <class T>
struct Plan {
    Spectral<T> run{};
    std::size_t parts = 0, scratch_size = 0;
    T *memory = nullptr;  // one allocation, all below in it
    T *scratch = nullptr, *twiddles = nullptr, *lane_twiddles = nullptr;
    T *rows = nullptr, *columns = nullptr, *offsets = nullptr;  // one of each a sub-step

    ~Plan() { ::operator delete(memory, std::align_val_t{ALIGNMENT}); }
};

template <class T>
void fill_twiddles(Plan<T> &plan) {
    using nlse::kernels::TWIDDLES;
    const std::size_t lanes = plan.run.kernels->lanes;
    const std::size_t blocks = std::max(plan.run.ny, plan.run.nx) / 4;
    for (std::size_t b = 0; b < blocks; ++b) {
        for (std::size_t m = 0; m < TWIDDLES; ++m) {
            T *w = plan.twiddles + 2 * (b * TWIDDLES + m);
            put_turn(w, w + 1, turns(b) / 4 * static_cast<double>(m + 1));
        }
    }
    for (std::size_t v = 0; v < plan.run.nx / lanes; ++v) {
        const std::size_t group = v / lanes * lanes, level = v % lanes;
        for (std::size_t lane = 0; lane < lanes; ++lane) {
            T *w = plan.lane_twiddles + 2 * v * lanes + lane;
            put_turn(w, w + lanes,
                     turns(group + lane) * static_cast<double>(level) /
                         static_cast<double>(lanes));
        }
    }
}

template <class T>
Plan<T> *create(std::size_t ny, std::size_t nx, std::size_t parts) {
    using namespace nlse::kernels;
    constexpr std::size_t SUBSTEPS = NLSE_CPU_SPECTRAL_MAX_SUBSTEPS;
    constexpr std::size_t LINE = LINE_BYTES / sizeof(T);
    auto *plan = new (std::nothrow) Plan<T>;
    if (plan == nullptr) {
        return nullptr;
    }
    Spectral<T> &run = plan->run;
    run.kernels = &table<T>();
    run.ny = ny;
    run.nx = nx;
    run.outer = first_radix(ny);
    run.stride = 2 * nx + PAD_LINES * LINE;
    plan->parts = parts;
    plan->scratch_size = spectral_scratch(run) + PAD_LINES * LINE;
    // A row more than the state's: the passes prefetch the one after the last.
    const std::size_t state = (ny + 1) * run.stride, scratch = parts * plan->scratch_size;
    const std::size_t twiddles = 2 * TWIDDLES * std::max(ny, nx) / 4;
    const std::size_t size = state + scratch + twiddles + 2 * nx + 2 * SUBSTEPS * (ny + 2 * nx);
    plan->memory = static_cast<T *>(
        ::operator new(size * sizeof(T), std::align_val_t{ALIGNMENT}, std::nothrow));
    if (plan->memory == nullptr) {
        delete plan;
        return nullptr;
    }
#if defined(__linux__)
    // Advice: a kernel without huge pages runs the plan on small ones.
    (void)madvise(plan->memory, size * sizeof(T), MADV_HUGEPAGE);
#endif
    run.state = plan->memory;
    plan->scratch = run.state + state;
    plan->twiddles = plan->scratch + scratch;
    plan->lane_twiddles = plan->twiddles + twiddles;
    plan->rows = plan->lane_twiddles + 2 * nx;
    plan->columns = plan->rows + 2 * SUBSTEPS * ny;
    plan->offsets = plan->columns + 2 * SUBSTEPS * nx;
    run.twiddles = plan->twiddles;
    run.lane_twiddles = plan->lane_twiddles;
    fill_twiddles(*plan);
    return plan;
}

// `factor`'s nx values in the order of the state's vectors, split, times scale.
template <class T>
void put_along_x(const Plan<T> &plan, const T *factor, T scale, T *out) {
    const std::size_t lanes = plan.run.kernels->lanes, nx = plan.run.nx;
    for (std::size_t v = 0; v < nx / lanes; ++v) {
        const std::size_t group = v / lanes * lanes, level = v % lanes;
        for (std::size_t lane = 0; lane < lanes; ++lane) {
            const auto k = static_cast<std::size_t>(
                turns(group + lane) * static_cast<double>(nx / lanes)) + level * (nx / lanes);
            out[2 * v * lanes + lane] = scale * factor[2 * k];
            out[(2 * v + 1) * lanes + lane] = scale * factor[2 * k + 1];
        }
    }
}

// What the factors, which carry 1/(nx ny), are multiplied by: the row pass
// divides what it writes by the levels it transforms, nx and the outermost along
// y, so that the state means the same before and after a column pass.
template <class T>
T factor_scale(const Spectral<T> &run) {
    return static_cast<T>(run.nx * run.outer);
}

// Sub-step k's factors, in the transforms' order.
template <class T>
void put_factors(Plan<T> &plan, const nlse_cpu_spectral_run &run, std::size_t k) {
    const std::size_t ny = plan.run.ny, nx = plan.run.nx;
    const T scale = factor_scale(plan.run);
    const T *rows = static_cast<const T *>(run.rows[k]);
    T *out = plan.rows + 2 * k * ny;
    for (std::size_t b = 0; b < ny; ++b) {
        const auto row = static_cast<std::size_t>(turns(b) * static_cast<double>(ny));
        out[2 * b] = scale * rows[2 * row];
        out[2 * b + 1] = scale * rows[2 * row + 1];
    }
    put_along_x(plan, static_cast<const T *>(run.columns[k]), T(1), plan.columns + 2 * k * nx);
    if (run.offsets[k] != nullptr) {
        put_along_x(plan, static_cast<const T *>(run.offsets[k]), scale,
                    plan.offsets + 2 * k * nx);
    }
}

// One pass: every share takes tasks from `next` until none is left, on scratch
// of its own.
template <class T>
struct Pass {
    const Plan<T> &plan;
    bool columns;
    RowPass rows;
    std::size_t tasks;
    std::atomic<std::size_t> next{0};
};

template <class T>
void take_tasks(void *context, std::size_t share) {
    auto &pass = *static_cast<Pass<T> *>(context);
    const Spectral<T> &run = pass.plan.run;
    T *scratch = pass.plan.scratch + share * pass.plan.scratch_size;
    for (;;) {
        const std::size_t task = pass.next.fetch_add(1, std::memory_order_relaxed);
        if (task >= pass.tasks) {
            break;
        } else if (pass.columns) {
            run.kernels->spectral_columns(run, task, scratch);
        } else {
            for (std::size_t j = task * TASK_ROWS; j < (task + 1) * TASK_ROWS; ++j) {
                run.kernels->spectral_rows(run, pass.rows, j, scratch);
            }
        }
    }
}

template <class T>
int run_columns(const Plan<T> &plan) {
    using namespace nlse::kernels;
    const std::size_t bands = 2 * plan.run.nx * sizeof(T) / (BAND_LINES * LINE_BYTES);
    Pass<T> pass{plan, true, RowPass::Turn, bands * plan.run.outer};
    return nlse::pool::parallel_for(plan.parts, take_tasks<T>, &pass);
}

template <class T>
int run_rows(Plan<T> &plan, RowPass rows, const double (&lengths)[2]) {
    plan.run.lengths[0] = static_cast<T>(lengths[0]);
    plan.run.lengths[1] = static_cast<T>(lengths[1]);
    Pass<T> pass{plan, false, rows, plan.run.ny / plan.run.outer / TASK_ROWS};
    return nlse::pool::parallel_for(plan.parts, take_tasks<T>, &pass);
}

// Whether every factor and length the run reads is there.
bool complete(const nlse_cpu_spectral_run &run) {
    const bool one = run.n_steps == 1 && run.substeps == 1;
    bool whole = run.n_steps >= 1 && run.substeps >= 1 &&
                 run.substeps <= NLSE_CPU_SPECTRAL_MAX_SUBSTEPS;
    for (std::size_t k = 0; whole && k < run.substeps; ++k) {
        whole = run.rows[k] != nullptr && run.columns[k] != nullptr &&
                (run.offsets[k] == nullptr) == (run.offsets[0] == nullptr) &&
                (one || run.lengths[k][0] != 0);
    }
    return whole;
}

// `turns` consecutive sub-steps of the run from sub-step `first` on, from the
// field and back to it, with `opening` before them and `closing` after the last.
template <class T>
int run_turns(Plan<T> &plan, const nlse_cpu_spectral_run &run, std::size_t first,
              std::size_t turns, double opening, const double (&closing)[2]) {
    Spectral<T> &s = plan.run;
    const bool increments = run.offsets[0] != nullptr;
    // One sub-step's state is the increment alone, which the field takes.
    const bool add = increments && turns == 1;
    s.accumulate = increments && !add;
    const double before[2] = {opening, 0};
    int status = run_rows(plan, RowPass::Enter, before);
    for (std::size_t turn = 0; status == NLSE_CPU_OK && turn < turns; ++turn) {
        const std::size_t k = (first + turn) % run.substeps;
        s.rows = plan.rows + 2 * k * s.ny;
        s.columns = plan.columns + 2 * k * s.nx;
        s.offsets = increments ? plan.offsets + 2 * k * s.nx : nullptr;
        status = run_columns(plan);
        if (status == NLSE_CPU_OK && turn + 1 < turns) {
            status = run_rows(plan, RowPass::Turn, run.lengths[k]);
        }
    }
    if (status == NLSE_CPU_OK) {
        status = run_rows(plan, add ? RowPass::Add : RowPass::Leave, closing);
    }
    return status;
}

template <class T>
int execute(Plan<T> &plan, T *field, const nlse_cpu_spectral_run &run) {
    Spectral<T> &s = plan.run;
    for (std::size_t k = 0; k < run.substeps; ++k) put_factors(plan, run, k);
    s.field = field;
    s.potential = static_cast<const T *>(run.potential);
    s.complex_potential = run.complex_potential != 0;
    s.scalars = at_width<T>(0, run.alpha, run.g, run.isat);
    int status = NLSE_CPU_OK;
    if (run.n_steps == 1 && run.offsets[0] != nullptr) {
        // Runs of one step follow each other: the round-off of leaving the field
        // and coming back would add up over them, an increment's does not.
        for (std::size_t k = 0; status == NLSE_CPU_OK && k < run.substeps; ++k) {
            status = run_turns(plan, run, k, 1, k == 0 ? run.opening : 0,
                               k + 1 == run.substeps ? run.closing : run.lengths[k]);
        }
    } else {
        status = run_turns(plan, run, 0, run.n_steps * run.substeps, run.opening, run.closing);
    }
    return status == NLSE_CPU_OK ? NLSE_CPU_OK : NLSE_CPU_NO_THREADS;
}

bool taken(std::size_t points) {
    return points >= NLSE_CPU_SPECTRAL_MIN_POINTS && std::has_single_bit(points);
}

}  // namespace

struct nlse_cpu_spectral_plan {
    Plan<float> *c64;
    Plan<double> *c128;  // one of the two
};

nlse_cpu_spectral_plan *nlse_cpu_spectral_create(size_t ny, size_t nx, size_t complex_bytes,
                                                 size_t parts) {
    const bool single = complex_bytes == 2 * sizeof(float);
    if (!taken(ny) || !taken(nx) || parts == 0 ||
        (!single && complex_bytes != 2 * sizeof(double))) {
        return nullptr;
    }
    auto *plan = new (std::nothrow) nlse_cpu_spectral_plan{nullptr, nullptr};
    if (plan != nullptr && single) {
        plan->c64 = create<float>(ny, nx, parts);
    } else if (plan != nullptr) {
        plan->c128 = create<double>(ny, nx, parts);
    }
    if (plan != nullptr && plan->c64 == nullptr && plan->c128 == nullptr) {
        delete plan;
        plan = nullptr;
    }
    return plan;
}

void nlse_cpu_spectral_destroy(nlse_cpu_spectral_plan *plan) {
    if (plan != nullptr) {
        delete plan->c64;
        delete plan->c128;
        delete plan;
    }
}

int nlse_cpu_spectral_execute(nlse_cpu_spectral_plan *plan, void *field,
                              const nlse_cpu_spectral_run *run) {
    if (plan == nullptr || field == nullptr || run == nullptr || !complete(*run)) {
        return NLSE_CPU_BAD_ARGUMENT;
    } else if (plan->c64 != nullptr) {
        return execute(*plan->c64, static_cast<float *>(field), *run);
    } else {
        return execute(*plan->c128, static_cast<double *>(field), *run);
    }
}
