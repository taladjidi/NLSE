// Split steps of lines (include/nlse_cpu_line.h): plans, and the lines of a run
// shared out on the core's pool.
#include "line.h"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstddef>
#include <new>

#include "kernels.h"
#include "nlse_cpu.h"
#include "nlse_cpu_line.h"
#include "pool.h"
#include "twiddles.h"

namespace {

using nlse::kernels::at_width;
using nlse::kernels::Between;
using nlse::kernels::Line;
using nlse::kernels::LINE_BYTES;
using nlse::kernels::LineMedium;
using nlse::kernels::MAX_COMPONENTS;
using nlse::kernels::SPAN;

// Points of a line and threads of the largest plan: its bytes stay below 2^63.
constexpr std::size_t MAX_POINTS = std::size_t{1} << 28;
constexpr std::size_t MAX_PARTS = std::size_t{1} << 20;

template <class T>
struct Plan {
    Line<T> line{};
    std::size_t parts = 0;
    T *memory = nullptr;  // both tables, then a scratch a part and component
    T *scratch = nullptr;

    ~Plan() { ::operator delete(memory, std::align_val_t{LINE_BYTES}); }
};

template <class T>
Plan<T> *create(std::size_t nx, std::size_t components, std::size_t parts) {
    using namespace nlse::kernels;
    auto *plan = new (std::nothrow) Plan<T>;
    if (plan == nullptr) {
        return nullptr;
    }
    Line<T> &line = plan->line;
    line.kernels = &table<T>();
    line.nx = nx;
    line.components = components;
    const std::size_t lanes = line.kernels->lanes;
    // A whole number of cache lines, as every array of vectors here starts one.
    const std::size_t blocks = std::max(nx / lanes / 4, LINE_BYTES / sizeof(T));
    const std::size_t tables = 2 * nx + 2 * TWIDDLES * blocks;
    const std::size_t size = tables + parts * components * line_scratch<T>(nx);
    plan->parts = parts;
    plan->memory = static_cast<T *>(
        ::operator new(size * sizeof(T), std::align_val_t{LINE_BYTES}, std::nothrow));
    if (plan->memory == nullptr) {
        delete plan;
        return nullptr;
    }
    fill_lane_twiddles(plan->memory, nx, lanes);
    fill_twiddles(plan->memory + 2 * nx, blocks);
    line.lane_twiddles = plan->memory;
    line.twiddles = plan->memory + 2 * nx;
    plan->scratch = plan->memory + tables;
    return plan;
}

template <class T>
struct Members {
    const Plan<T> &plan;
    const Line<T> &line;  // but for what stands between its linear steps
    const nlse_cpu_line_run &run;
    T *field;
    std::atomic<std::size_t> next{0};
};

// Two nonlinear lengths, a pair's rotation by omega in between.
template <class T>
Between<T> between(double first, double second, double omega) {
    const double angle = omega * (first + second);
    return {static_cast<T>(first), static_cast<T>(second), std::cos(angle), std::sin(angle)};
}

// One share: a member after the other until none is left, on scratch of its own.
template <class T>
void take_lines(void *context, std::size_t share) {
    auto &members = *static_cast<Members<T> *>(context);
    const nlse_cpu_line_run &run = members.run;
    Line<T> line = members.line;
    const std::size_t components = line.components;
    T *scratch =
        members.plan.scratch + share * components * nlse::kernels::line_scratch<T>(line.nx);
    for (;;) {
        const std::size_t i = members.next.fetch_add(1, std::memory_order_relaxed);
        if (i >= run.members) break;
        const nlse_cpu_line_medium *own = run.media + i * components;
        LineMedium<T> media[MAX_COMPONENTS];
        for (std::size_t c = 0; c < components; ++c) {
            const double other = components == 2 ? own[1 - c].alpha : 0;
            media[c] = {static_cast<const T *>(own[c].potential), own[c].complex_potential != 0,
                        at_width<T>(0, own[c].alpha, own[c].g, own[c].isat, own[c].g12,
                                    own[c].isat2, other)};
        }
        line.opening = between<T>(0, run.opening, own->omega);  // a pair turns first
        line.closing = between<T>(run.closing[0], run.closing[1], own->omega);
        for (std::size_t k = 0; k < line.substeps; ++k) {
            line.after[k] = between<T>(run.lengths[k][0], run.lengths[k][1], own->omega);
        }
        line.kernels->line_run(line, media, members.field + 2 * i * components * line.nx, scratch);
    }
}

template <class T>
int execute(const Plan<T> &plan, T *field, const nlse_cpu_line_run &run) {
    Line<T> line = plan.line;
    line.turns = run.n_steps * run.substeps;
    line.substeps = run.substeps;
    line.increments = run.increments != 0;
    for (std::size_t k = 0; k < run.substeps; ++k) {
        line.factors[k] = static_cast<const T *>(run.factors[k]);
    }
    // As the kernels: a thread is worth SPAN elements stepped.
    const std::size_t spans = run.members * line.components * line.nx * line.turns / SPAN;
    const std::size_t shares = std::clamp<std::size_t>(spans, 1, std::min(plan.parts, run.members));
    Members<T> members{plan, line, run, field};
    return nlse::pool::parallel_for(shares, take_lines<T>, &members);
}

template <class T>
int order(const Plan<T> &plan, const void *propagator, void *ordered) {
    const Line<T> &line = plan.line;
    for (std::size_t at = 0; at < 2 * line.components * line.nx; at += 2 * line.nx) {
        nlse::kernels::order_along_x(static_cast<const T *>(propagator) + at, line.nx,
                                     line.kernels->lanes, T(1), static_cast<T *>(ordered) + at);
    }
    return NLSE_CPU_OK;
}

// Whether every array and count the run reads is there.
bool complete(const nlse_cpu_line_run &run) {
    bool whole = run.n_steps >= 1 && run.substeps >= 1 &&
                 run.substeps <= NLSE_CPU_LINE_MAX_SUBSTEPS && run.members >= 1 &&
                 run.media != nullptr;
    for (std::size_t k = 0; whole && k < run.substeps; ++k) whole = run.factors[k] != nullptr;
    return whole;
}

}  // namespace

struct nlse_cpu_line_plan {
    Plan<float> *c64;
    Plan<double> *c128;  // one of the two
};

nlse_cpu_line_plan *nlse_cpu_line_create(size_t nx, size_t complex_bytes, size_t components,
                                         size_t parts) {
    const bool single = complex_bytes == 2 * sizeof(float);
    if (nx < NLSE_CPU_LINE_MIN_POINTS || nx > MAX_POINTS || !std::has_single_bit(nx) ||
        components == 0 || components > MAX_COMPONENTS || parts == 0 || parts > MAX_PARTS ||
        (!single && complex_bytes != 2 * sizeof(double))) {
        return nullptr;
    }
    auto *plan = new (std::nothrow) nlse_cpu_line_plan{nullptr, nullptr};
    if (plan != nullptr && single) {
        plan->c64 = create<float>(nx, components, parts);
    } else if (plan != nullptr) {
        plan->c128 = create<double>(nx, components, parts);
    }
    if (plan != nullptr && plan->c64 == nullptr && plan->c128 == nullptr) {
        delete plan;
        plan = nullptr;
    }
    return plan;
}

void nlse_cpu_line_destroy(nlse_cpu_line_plan *plan) {
    if (plan != nullptr) {
        delete plan->c64;
        delete plan->c128;
        delete plan;
    }
}

int nlse_cpu_line_order(const nlse_cpu_line_plan *plan, const void *propagator, void *ordered) {
    if (plan == nullptr || propagator == nullptr || ordered == nullptr) {
        return NLSE_CPU_BAD_ARGUMENT;
    } else if (plan->c64 != nullptr) {
        return order(*plan->c64, propagator, ordered);
    } else {
        return order(*plan->c128, propagator, ordered);
    }
}

int nlse_cpu_line_execute(nlse_cpu_line_plan *plan, void *field, const nlse_cpu_line_run *run) {
    if (plan == nullptr || field == nullptr || run == nullptr || !complete(*run)) {
        return NLSE_CPU_BAD_ARGUMENT;
    } else if (plan->c64 != nullptr) {
        return execute(*plan->c64, static_cast<float *>(field), *run);
    } else {
        return execute(*plan->c128, static_cast<double *>(field), *run);
    }
}
