// NLSE_radial's linear step (include/nlse_cpu.h), on groups of rows a vector
// wide, over T's upper triangle once a product. A fixed count of shares of it add
// into sums of their own, gathered in share order: no bit depends on the thread
// count, nor on the group a row falls in (its lane takes the group's operations).
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <exception>
#include <mutex>
#include <vector>

#include "nlse_cpu.h"
#include "pool.h"

namespace {

using Index = std::ptrdiff_t;

// Bytes of a node of a group: one AVX2 register, two of NEON or SSE.
constexpr std::size_t VECTOR_BYTES = 32;
// Running sums of a row's dot product: an add does not wait for the one before.
constexpr Index CHAINS = 4;
// Shares of T's upper triangle, as many entries each: fixed, so the sums' order
// is. 12 is one per M3 Max performance core (0.38 ms at N = 2048 against 0.59 for
// 24, its efficiency cores taking shares); a Ryzen 3 4100's step is 22% slower.
constexpr Index SHARES = 12;
// Nodes of a scatter or gather task.
constexpr Index GATHER_NODES = 256;

// Bytes of a vector register at the base flags: AVX's 32, else SSE2's or NEON's 16.
// A node is worked on in parts this wide: GCC splats a scalar into a wider vector
// through the stack, 15 times slower on a Zen 2.
#if defined(__AVX__)
constexpr std::size_t REGISTER_BYTES = 32;
#else
constexpr std::size_t REGISTER_BYTES = 16;
#endif
constexpr Index PARTS = VECTOR_BYTES / REGISTER_BYTES;

template <class R>
struct Lanes;
template <>
struct Lanes<double> {
    typedef double Node __attribute__((vector_size(VECTOR_BYTES)));
    typedef double Part __attribute__((vector_size(REGISTER_BYTES), may_alias));
};
template <>
struct Lanes<float> {
    typedef float Node __attribute__((vector_size(VECTOR_BYTES)));
    typedef float Part __attribute__((vector_size(REGISTER_BYTES), may_alias));
};

// What a pass of one call reads and writes. Rows past `rows` in the last
// group are zero in the state and never stored.
template <class R>
struct Radial {
    using Node = typename Lanes<R>::Node;
    static constexpr Index ROWS = VECTOR_BYTES / (2 * sizeof(R));  // rows a group

    R *field;  // (rows, nodes) interleaved complex
    const R *matrix;
    const R *scale;
    const R *multiplier;  // (nodes,) interleaved complex
    Index rows, nodes, groups;
    bool increment;
    Node *state;  // (groups, nodes)
    Node *sums;   // (SHARES, groups, nodes), zero between products
    Index first[SHARES + 1];  // each share's first row of T
};

// The first row of share `share`: shares of the upper triangle hold as many entries.
Index first_row(Index nodes, Index share) {
    return nodes - std::llround(double(nodes) * std::sqrt(1.0 - double(share) / SHARES));
}

// Row i of the symmetric product on one group, PARTS parts a node:
// sums[i] += T[i, i:] . state[i:], and sums[j] += T[i, j] state[i] for j > i.
template <class R, class Part = typename Lanes<R>::Part>
void symmetric_row(const R *__restrict entries, const Part *__restrict state,
                   Part *__restrict sums, Index i, Index nodes) {
    Part mine[PARTS], dot[CHAINS][PARTS] = {};
    for (Index part = 0; part < PARTS; ++part) {
        mine[part] = state[i * PARTS + part];
        dot[0][part] = entries[i] * mine[part];
    }
    Index j = i + 1;
    for (; j + CHAINS <= nodes; j += CHAINS) {
        for (Index chain = 0; chain < CHAINS; ++chain) {
            const R entry = entries[j + chain];
            for (Index part = 0; part < PARTS; ++part) {
                const Index at = (j + chain) * PARTS + part;
                dot[chain][part] += entry * state[at];
                sums[at] += entry * mine[part];
            }
        }
    }
    for (; j < nodes; ++j) {
        for (Index part = 0; part < PARTS; ++part) {
            dot[0][part] += entries[j] * state[j * PARTS + part];
            sums[j * PARTS + part] += entries[j] * mine[part];
        }
    }
    for (Index part = 0; part < PARTS; ++part) {
        for (Index chain = 1; chain < CHAINS; ++chain) {
            dot[0][part] += dot[chain][part];
        }
        sums[i * PARTS + part] += dot[0][part];
    }
}

// Share `share` adds its rows of T state into its sums, row by row over the groups.
template <class R>
void product(void *context, std::size_t share) {
    const Radial<R> &job = *static_cast<const Radial<R> *>(context);
    const Index nodes = job.nodes;
    for (Index i = job.first[share]; i < job.first[share + 1]; ++i) {
        for (Index group = 0; group < job.groups; ++group) {
            const Index sum = (Index(share) * job.groups + group) * nodes;
            using Part = typename Lanes<R>::Part;
            symmetric_row<R>(job.matrix + i * nodes,
                             reinterpret_cast<const Part *>(job.state + group * nodes),
                             reinterpret_cast<Part *>(job.sums + sum), i, nodes);
        }
    }
}

// Nodes [first, last) of a scatter or gather task.
template <class R>
void task_nodes(const Radial<R> &job, std::size_t task, Index &first, Index &last) {
    first = Index(task) * GATHER_NODES;
    last = std::min(first + GATHER_NODES, job.nodes);
}

// state = scale * field, a group's lanes past `rows` zero.
template <class R>
void scatter(void *context, std::size_t task) {
    const Radial<R> &job = *static_cast<const Radial<R> *>(context);
    Index first, last;
    task_nodes(job, task, first, last);
    for (Index group = 0; group < job.groups; ++group) {
        for (Index j = first; j < last; ++j) {
            typename Radial<R>::Node node = {};
            for (Index lane = 0; lane < Radial<R>::ROWS; ++lane) {
                const Index row = group * Radial<R>::ROWS + lane;
                if (row < job.rows) {
                    const R *value = job.field + 2 * (row * job.nodes + j);
                    node[2 * lane] = job.scale[j] * value[0];
                    node[2 * lane + 1] = job.scale[j] * value[1];
                } else {
                    break;  // the rest of the group stays zero
                }
            }
            job.state[group * job.nodes + j] = node;
        }
    }
}

// Node j's product on a group: its shares' sums in share order, zeroed after.
// Written to `total`, not returned: GCC warns a wide vector return changes the ABI.
template <class R>
void gathered(const Radial<R> &job, Index group, Index j,
              typename Lanes<R>::Node &total) {
    total = typename Lanes<R>::Node{};
    for (Index share = 0; share < SHARES && job.first[share] <= j; ++share) {
        auto &sum = job.sums[(share * job.groups + group) * job.nodes + j];
        total += sum;
        sum = typename Lanes<R>::Node{};
    }
}

// state = multiplier * the first product.
template <class R>
void gather_spectral(void *context, std::size_t task) {
    const Radial<R> &job = *static_cast<const Radial<R> *>(context);
    Index first, last;
    task_nodes(job, task, first, last);
    for (Index group = 0; group < job.groups; ++group) {
        for (Index j = first; j < last; ++j) {
            typename Lanes<R>::Node g;
            gathered(job, group, j, g);
            const R re = job.multiplier[2 * j], im = job.multiplier[2 * j + 1];
            typename Lanes<R>::Node node;
            for (Index lane = 0; lane < Radial<R>::ROWS; ++lane) {
                node[2 * lane] = g[2 * lane] * re - g[2 * lane + 1] * im;
                node[2 * lane + 1] = g[2 * lane] * im + g[2 * lane + 1] * re;
            }
            job.state[group * job.nodes + j] = node;
        }
    }
}

// field = [field +] the second product / scale, on the rows the field has.
template <class R>
void gather_field(void *context, std::size_t task) {
    const Radial<R> &job = *static_cast<const Radial<R> *>(context);
    Index first, last;
    task_nodes(job, task, first, last);
    for (Index group = 0; group < job.groups; ++group) {
        for (Index j = first; j < last; ++j) {
            typename Lanes<R>::Node g;
            gathered(job, group, j, g);
            for (Index lane = 0; lane < Radial<R>::ROWS; ++lane) {
                const Index row = group * Radial<R>::ROWS + lane;
                if (row < job.rows) {
                    R *value = job.field + 2 * (row * job.nodes + j);
                    const R re = g[2 * lane] / job.scale[j];
                    const R im = g[2 * lane + 1] / job.scale[j];
                    value[0] = job.increment ? value[0] + re : re;
                    value[1] = job.increment ? value[1] + im : im;
                } else {
                    break;  // padding lanes
                }
            }
        }
    }
}

// The scratch of one width: grown, never shrunk; the sums are zero between calls.
template <class R>
struct Scratch {
    std::vector<typename Lanes<R>::Node> state, sums;
};

template <class R>
Scratch<R> &scratch() {
    static Scratch<R> held;
    return held;
}

std::mutex &calls() {
    static std::mutex held;  // one radial step at a time: the scratch is shared
    return held;
}

// The passes in order; on a failed one the sums go back to zero for the next call.
template <class R>
int run(Radial<R> &job, Scratch<R> &held) {
    const auto node_tasks = std::size_t((job.nodes + GATHER_NODES - 1) / GATHER_NODES);
    const struct {
        nlse::pool::Task task;
        std::size_t count;
    } passes[] = {{scatter<R>, node_tasks},         {product<R>, SHARES},
                  {gather_spectral<R>, node_tasks}, {product<R>, SHARES},
                  {gather_field<R>, node_tasks}};
    for (const auto &pass : passes) {
        if (nlse::pool::parallel_for(pass.count, pass.task, &job) != 0) {
            std::fill(held.sums.begin(), held.sums.end(), typename Lanes<R>::Node{});
            return NLSE_CPU_NO_THREADS;
        } else {
            continue;
        }
    }
    return NLSE_CPU_OK;
}

template <class R>
int radial_multiply(R *field, size_t rows, size_t nodes, const R *matrix,
                    const R *scale, const R *multiplier, int increment) {
    if (field == nullptr || matrix == nullptr || scale == nullptr ||
        multiplier == nullptr || rows == 0 || nodes == 0) {
        return NLSE_CPU_BAD_ARGUMENT;
    } else {
        try {
            const std::lock_guard<std::mutex> lock(calls());
            Scratch<R> &held = scratch<R>();
            Radial<R> job{field, matrix, scale, multiplier, Index(rows), Index(nodes), 0,
                          increment != 0, nullptr, nullptr, {}};
            job.groups = (job.rows + Radial<R>::ROWS - 1) / Radial<R>::ROWS;
            const std::size_t span = std::size_t(job.groups * job.nodes);
            if (held.state.size() < span) {
                held.state.resize(span);
                held.sums.assign(span * SHARES, typename Lanes<R>::Node{});
            } else {
                // the sums are zero from the last call's gathers
            }
            job.state = held.state.data();
            job.sums = held.sums.data();
            for (Index share = 0; share <= SHARES; ++share) {
                job.first[share] = first_row(job.nodes, share);
            }
            return run(job, held);
        } catch (const std::exception &) {
            return NLSE_CPU_NO_THREADS;  // the scratch could not grow
        }
    }
}

}  // namespace

extern "C" {

int nlse_cpu_radial_multiply_c64(float *field, size_t rows, size_t nodes,
                                 const float *matrix, const float *scale,
                                 const float *multiplier, int increment) {
    return radial_multiply(field, rows, nodes, matrix, scale, multiplier, increment);
}
int nlse_cpu_radial_multiply_c128(double *field, size_t rows, size_t nodes,
                                  const double *matrix, const double *scale,
                                  const double *multiplier, int increment) {
    return radial_multiply(field, rows, nodes, matrix, scale, multiplier, increment);
}

}  // extern "C"
