// The split step and RK4 in the mixed domain (include/nlse_cpu_spectral.h):
// plans, and the passes of a run on the core's pool.
#include "spectral.h"

#include <atomic>
#include <bit>
#include <cmath>
#include <cstddef>
#include <iterator>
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
using nlse::kernels::Stage;
using nlse::kernels::table;

// Bytes of a huge page of x86-64 Linux, on which the state is laid out: a
// column pass touches a page a row otherwise.
constexpr std::size_t ALIGNMENT = std::size_t{1} << 21;

// Cache lines between a row of the state and the next: rows a power of two
// apart fall in the same cache sets.
constexpr std::size_t PAD_LINES = 5;

// Rows j, and those each joins, one share of a row pass takes at once.
constexpr std::size_t TASK_ROWS = 4;

// Fields RK4's stages take besides the state: the next one's, a slope and the
// sum of the slopes.
constexpr std::size_t STAGE_FIELDS = 3;

// What each of the four stages does with its slope.
constexpr Stage STAGES[] = {Stage::First, Stage::Middle, Stage::Middle, Stage::Last};

// The lengths of a row pass without a nonlinear step.
constexpr double NOTHING[2] = {0, 0};

// Points along an axis and parts of the largest plan: its bytes stay below 2^63.
constexpr std::size_t MAX_POINTS = std::size_t{1} << 28;
constexpr std::size_t MAX_PARTS = std::size_t{1} << 20;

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

// `count` Ts on huge pages where the system has them, or null.
template <class T>
T *allocate(std::size_t count) {
    void *memory =
        ::operator new(count * sizeof(T), std::align_val_t{ALIGNMENT}, std::nothrow);
#if defined(__linux__)
    // Advice: a kernel without huge pages runs the plan on small ones.
    if (memory != nullptr) (void)madvise(memory, count * sizeof(T), MADV_HUGEPAGE);
#endif
    return static_cast<T *>(memory);
}

// Ts of a field laid out as the state. A row more than the grid's: the passes
// prefetch the one after the last.
template <class T>
std::size_t state_size(const Spectral<T> &run) {
    return (run.ny + 1) * run.stride;
}

template <class T>
struct Plan {
    Spectral<T> run{};
    std::size_t parts = 0, scratch_size = 0;
    bool entered = false;  // whether the run has left its first pass, which may write the field
    T *memory = nullptr;  // one allocation, all below in it
    T *scratch = nullptr, *twiddles = nullptr, *lane_twiddles = nullptr;
    T *rows = nullptr, *columns = nullptr, *offsets = nullptr;  // one of each a sub-step
    T *stages = nullptr;  // RK4's STAGE_FIELDS, from its first run on

    ~Plan() {
        ::operator delete(memory, std::align_val_t{ALIGNMENT});
        ::operator delete(stages, std::align_val_t{ALIGNMENT});
    }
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
    const std::size_t state = state_size(run), scratch = parts * plan->scratch_size;
    const std::size_t twiddles = 2 * TWIDDLES * std::max(ny, nx) / 4;
    const std::size_t size = state + scratch + twiddles + 2 * nx + 2 * SUBSTEPS * (ny + 2 * nx);
    plan->memory = allocate<T>(size);
    if (plan->memory == nullptr) {
        delete plan;
        return nullptr;
    }
    plan->scratch = plan->memory + state;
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

// `factor`'s ny values in the order of the block's rows, times scale.
template <class T>
void put_along_y(const Plan<T> &plan, const T *factor, T scale, T *out) {
    const std::size_t ny = plan.run.ny;
    for (std::size_t b = 0; b < ny; ++b) {
        const auto row = static_cast<std::size_t>(turns(b) * static_cast<double>(ny));
        out[2 * b] = scale * factor[2 * row];
        out[2 * b + 1] = scale * factor[2 * row + 1];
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
    const std::size_t nx = plan.run.nx;
    const T scale = factor_scale(plan.run);
    put_along_y(plan, static_cast<const T *>(run.rows[k]), scale,
                plan.rows + 2 * k * plan.run.ny);
    put_along_x(plan, static_cast<const T *>(run.columns[k]), T(1), plan.columns + 2 * k * nx);
    if (run.offsets[k] != nullptr) {
        put_along_x(plan, static_cast<const T *>(run.offsets[k]), scale,
                    plan.offsets + 2 * k * nx);
    }
}

enum class Over { Rows, Columns, Stage };

// One pass: every share takes tasks from `next` until none is left, on scratch
// of its own.
template <class T>
struct Pass {
    const Plan<T> &plan;
    Over over;
    RowPass rows;  // Over::Rows'
    Stage stage;   // Over::Stage's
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
        if (task >= pass.tasks) break;
        switch (pass.over) {
        case Over::Rows:
            for (std::size_t j = task * TASK_ROWS; j < (task + 1) * TASK_ROWS; ++j) {
                run.kernels->spectral_rows(run, pass.rows, j, scratch);
            }
            break;
        case Over::Columns:
            run.kernels->spectral_columns(run, task, scratch);
            break;
        case Over::Stage:
            run.kernels->spectral_stage(run, pass.stage, task, scratch);
            break;
        }
    }
}

// The column pass, or `stage`'s where over is Over::Stage.
template <class T>
int run_columns(const Plan<T> &plan, Over over = Over::Columns, Stage stage = Stage::First) {
    using namespace nlse::kernels;
    const std::size_t bands = 2 * plan.run.nx * sizeof(T) / (BAND_LINES * LINE_BYTES);
    Pass<T> pass{plan, over, RowPass::Turn, stage, bands * plan.run.outer};
    return nlse::pool::parallel_for(plan.parts, take_tasks<T>, &pass);
}

template <class T>
int run_rows(Plan<T> &plan, RowPass rows, const double (&lengths)[2]) {
    plan.run.lengths[0] = static_cast<T>(lengths[0]);
    plan.run.lengths[1] = static_cast<T>(lengths[1]);
    Pass<T> pass{plan, Over::Rows, rows, Stage::First, plan.run.ny / plan.run.outer / TASK_ROWS};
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

template <class T>
int enter(Plan<T> &plan, const double (&lengths)[2]) {
    const int status = run_rows(plan, RowPass::Enter, lengths);
    plan.entered = plan.entered || status == NLSE_CPU_OK;
    return status;
}

// The pass a run closes on. There and back a complex64 field loses 3e-8 of its
// norm, always the same way, so a run by increments adds the field its change.
RowPass leaving(bool one, bool increments) {
    if (one) return RowPass::Add;
    return increments ? RowPass::Settle : RowPass::Leave;
}

// What a run returns, `status` its last pass's.
template <class T>
int outcome(const Plan<T> &plan, int status) {
    if (status == NLSE_CPU_OK) return NLSE_CPU_OK;
    return plan.entered ? NLSE_CPU_HALF_RUN : NLSE_CPU_NO_THREADS;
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
    int status = enter(plan, before);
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
        status = run_rows(plan, leaving(add, increments), closing);
    }
    return status;
}

// The field a run steps and what it steps through, the state in its own place.
template <class T, class Run>
void put_medium(Plan<T> &plan, T *field, const Run &run) {
    Spectral<T> &s = plan.run;
    plan.entered = false;
    s.state = s.into = plan.memory;
    s.field = field;
    s.potential = static_cast<const T *>(run.potential);
    s.complex_potential = run.complex_potential != 0;
    s.scalars = at_width<T>(0, run.alpha, run.g, run.isat);
}

template <class T>
int execute(Plan<T> &plan, T *field, const nlse_cpu_spectral_run &run) {
    for (std::size_t k = 0; k < run.substeps; ++k) put_factors(plan, run, k);
    put_medium(plan, field, run);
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
    return outcome(plan, status);
}

// Stage `index` of the four of a step of h: y' = L y + slope(y) in the mixed
// domain, the row pass its second term, the column pass its first and the sums.
template <class T>
int run_stage(Plan<T> &plan, std::size_t index, double h) {
    const double reach[] = {h / 2, h / 2, h, h / 6};  // of the slope the next field takes
    Spectral<T> &s = plan.run;
    const Stage kind = STAGES[index];
    T *const following = plan.stages;
    s.state = kind == Stage::First ? s.base : following;
    s.next = kind == Stage::Last ? s.base : following;
    s.into = kind == Stage::Middle ? s.slopes : s.sum;
    s.accumulate = kind == Stage::Last;
    s.reach = static_cast<T>(reach[index]);
    const int status = run_rows(plan, RowPass::Slope, NOTHING);
    return status == NLSE_CPU_OK ? run_columns(plan, Over::Stage, kind) : status;
}

template <class T>
int execute_rk4(Plan<T> &plan, T *field, const nlse_cpu_spectral_rk4_run &run) {
    Spectral<T> &s = plan.run;
    const std::size_t size = state_size(s);
    if (plan.stages == nullptr) plan.stages = allocate<T>(STAGE_FIELDS * size);
    if (plan.stages == nullptr) return NLSE_CPU_NO_MEMORY;
    const T scale = factor_scale(s);
    put_along_y(plan, static_cast<const T *>(run.rows), scale, plan.rows);
    put_along_x(plan, static_cast<const T *>(run.offsets), scale, plan.offsets);
    put_medium(plan, field, run);
    s.rows = plan.rows;
    s.columns = nullptr;
    s.offsets = plan.offsets;
    s.base = plan.memory;
    s.slopes = plan.stages + size;
    s.sum = s.slopes + size;
    // One complex64 step adds its increment to the field, as execute's.
    const bool single = sizeof(T) == sizeof(float), add = single && run.n_steps == 1;
    s.keep = add ? T(0) : T(1);
    int status = enter(plan, NOTHING);
    for (std::size_t i = 0; status == NLSE_CPU_OK && i < std::size(STAGES) * run.n_steps; ++i) {
        status = run_stage(plan, i % std::size(STAGES), run.h);
    }
    s.state = s.base;
    if (status == NLSE_CPU_OK) {
        status = run_rows(plan, leaving(add, single), NOTHING);
    }
    return outcome(plan, status);
}

bool taken(std::size_t points) {
    return points >= NLSE_CPU_SPECTRAL_MIN_POINTS && points <= MAX_POINTS &&
           std::has_single_bit(points);
}

}  // namespace

struct nlse_cpu_spectral_plan {
    Plan<float> *c64;
    Plan<double> *c128;  // one of the two
};

nlse_cpu_spectral_plan *nlse_cpu_spectral_create(size_t ny, size_t nx, size_t complex_bytes,
                                                 size_t parts) {
    const bool single = complex_bytes == 2 * sizeof(float);
    if (!taken(ny) || !taken(nx) || parts == 0 || parts > MAX_PARTS ||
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

int nlse_cpu_spectral_rk4(nlse_cpu_spectral_plan *plan, void *field,
                          const nlse_cpu_spectral_rk4_run *run) {
    if (plan == nullptr || field == nullptr || run == nullptr || run->n_steps == 0 ||
        run->rows == nullptr || run->offsets == nullptr) {
        return NLSE_CPU_BAD_ARGUMENT;
    } else if (plan->c64 != nullptr) {
        return execute_rk4(*plan->c64, static_cast<float *>(field), *run);
    } else {
        return execute_rk4(*plan->c128, static_cast<double *>(field), *run);
    }
}
