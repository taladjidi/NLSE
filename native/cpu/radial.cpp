// NLSE_radial's linear step (include/nlse_cpu.h) on groups of rows a vector wide,
// over T's upper triangle in tiles, each with partial sums of its own, gathered in
// block order: no bit depends on the thread count nor on a row's group (its lane
// takes the group's operations), only on the ISA's mad() (kernels.h radial_rows).
#include <algorithm>
#include <cstddef>
#include <exception>
#include <mutex>
#include <vector>

#include "kernels.h"
#include "nlse_cpu.h"
#include "pool.h"

namespace {

using Index = std::ptrdiff_t;
using nlse::kernels::RADIAL_NODE_BYTES;
using nlse::kernels::RADIAL_ROWS;

// Nodes of a tile's side: 256 against 128 and 512, timed on an M3 Max and a
// Ryzen 3 4100; on the Ryzen 256 and 512 are within the noise
// (docs/optimization-log.md).
constexpr Index TILE_NODES = 256;
constexpr Index TILE_ENTRIES = TILE_NODES * TILE_NODES;
// Groups of rows the passes take at once: the scratch follows the node count,
// not the batch (about 4 nodes^2 bytes at 32, the packed T's at complex128).
// Each chunk reads T again: 16 groups cost 5-10% at 64 rows on a Ryzen 3 4100.
constexpr Index CHUNK_GROUPS = 32;

enum class Product { FIRST, SECOND };

// What a pass of one call reads and writes. Rows past `rows` in the last
// group are zero in the inputs and never stored.
template <class R>
struct Radial {
    static constexpr Index NODE = RADIAL_NODE_BYTES / sizeof(R);  // reals a node
    static constexpr Index ROWS = NODE / 2;                        // rows a group

    R *field;  // (rows, nodes) interleaved complex
    const R *packed;  // T in tiles (nlse_cpu_radial_pack)
    const R *scale;
    const R *multiplier;  // (nodes,) interleaved complex
    Index rows, nodes, groups, blocks, tiles;
    bool increment;
    R *partials;  // (groups, blocks, blocks, TILE_NODES) nodes: [K][L] is T_KL in_L
    R *inputs;    // (tiles, 2, TILE_NODES) nodes: the first product's, per tile
    R *spectral;  // (groups, nodes) nodes: m * the first product
};

Index block_end(Index nodes, Index block) {
    return std::min(nodes, (block + 1) * TILE_NODES);
}

// Tile t's blocks I <= J: the off-diagonal tiles row by row, then the diagonal ones.
void tile_blocks(Index blocks, Index tile, Index &I, Index &J) {
    const Index off = blocks * (blocks - 1) / 2;
    if (tile >= off) {
        I = J = tile - off;
    } else {
        I = 0;
        for (Index row = blocks - 1; tile >= row; --row) {
            tile -= row;
            ++I;
        }
        J = I + 1 + tile;
    }
}

template <class R>
R *partial(const Radial<R> &job, Index group, Index K, Index L) {
    return job.partials + ((group * job.blocks + K) * job.blocks + L) * TILE_NODES * job.NODE;
}

// in[j - first] = scale * field over nodes [first, last) of a group.
template <class R>
void scaled(const Radial<R> &job, Index group, Index first, Index last, R *in) {
    std::fill(in, in + (last - first) * job.NODE, R(0));
    for (Index lane = 0; lane < job.ROWS && group * job.ROWS + lane < job.rows; ++lane) {
        const R *row = job.field + 2 * (group * job.ROWS + lane) * job.nodes;
        for (Index j = first; j < last; ++j) {
            in[(j - first) * job.NODE + 2 * lane] = job.scale[j] * row[2 * j];
            in[(j - first) * job.NODE + 2 * lane + 1] = job.scale[j] * row[2 * j + 1];
        }
    }
}

// Rows [i, i + count) of diagonal tile (I, I), count <= RADIAL_ROWS: their
// triangle row by row, then the rest of the tile together.
template <class R>
void diagonal_rows(const R *entries, const R *in, R *out, Index i, Index count, Index width) {
    constexpr Index NODE = Radial<R>::NODE;
    const auto &rows = nlse::kernels::table<R>().radial_rows;
    R near[RADIAL_ROWS * NODE], far[RADIAL_ROWS * NODE];
    for (Index k = 0; k < count; ++k) {
        const Index at = i + k + 1;
        rows(entries + k * TILE_NODES + at, TILE_NODES, 1, in + at * NODE, out + at * NODE,
             in + (i + k) * NODE, near + k * NODE, std::size_t(i + count - at));
    }
    rows(entries + i + count, TILE_NODES, std::size_t(count), in + (i + count) * NODE,
         out + (i + count) * NODE, in + i * NODE, far, std::size_t(width - i - count));
    for (Index k = 0; k < count; ++k) {
        const R diagonal = entries[k * TILE_NODES + i + k];
        for (Index real = 0; real < NODE; ++real) {
            const Index at = (i + k) * NODE + real;
            out[at] += diagonal * in[at] + near[k * NODE + real] + far[k * NODE + real];
        }
    }
}

// Tile `index` of product P on every group: T_IJ in_J into partial [I][J], and
// T_JI in_I into [J][I]; a diagonal tile both into [I][I]. The second product
// takes the tiles last first, the first's last still in cache.
template <class R, Product P>
void tile(void *context, std::size_t index) {
    const Radial<R> &job = *static_cast<const Radial<R> *>(context);
    constexpr Index NODE = Radial<R>::NODE;
    const Index t = P == Product::SECOND ? job.tiles - 1 - Index(index) : Index(index);
    Index I, J;
    tile_blocks(job.blocks, t, I, J);
    const Index i0 = I * TILE_NODES, i1 = block_end(job.nodes, I);
    const Index j0 = J * TILE_NODES, j1 = block_end(job.nodes, J);
    const R *entries = job.packed + t * TILE_ENTRIES;
    const auto &rows = nlse::kernels::table<R>().radial_rows;
    for (Index group = 0; group < job.groups; ++group) {
        const R *in_i, *in_j;
        switch (P) {
        case Product::FIRST: {
            R *buffer = job.inputs + t * 2 * TILE_NODES * NODE;
            scaled(job, group, j0, j1, buffer);
            if (I != J) scaled(job, group, i0, i1, buffer + TILE_NODES * NODE);
            in_j = buffer;
            in_i = I == J ? buffer : buffer + TILE_NODES * NODE;
            break;
        }
        case Product::SECOND:
            in_j = job.spectral + (group * job.nodes + j0) * NODE;
            in_i = job.spectral + (group * job.nodes + i0) * NODE;
            break;
        }
        R *across = partial(job, group, J, I);
        std::fill(across, across + (j1 - j0) * NODE, R(0));
        for (Index i = 0; i < i1 - i0; i += Index(RADIAL_ROWS)) {
            const Index count = std::min(Index(RADIAL_ROWS), i1 - i0 - i);
            if (I == J) {
                diagonal_rows(entries + i * TILE_NODES, in_j, across, i, count, j1 - j0);
            } else {
                rows(entries + i * TILE_NODES, TILE_NODES, std::size_t(count), in_j, across,
                     in_i + i * NODE, partial(job, group, I, J) + i * NODE,
                     std::size_t(j1 - j0));
            }
        }
    }
}

// Node j's product on a group: its partials in block order, into total.
template <class R>
void gathered(const Radial<R> &job, Index group, Index j, R *total) {
    const Index K = j / TILE_NODES, at = (j - K * TILE_NODES) * job.NODE;
    std::copy_n(partial(job, group, K, 0) + at, job.NODE, total);
    for (Index L = 1; L < job.blocks; ++L) {
        const R *add = partial(job, group, K, L) + at;
        for (Index real = 0; real < job.NODE; ++real) total[real] += add[real];
    }
}

// spectral = multiplier * the first product, on block `block`'s nodes.
template <class R>
void gather_spectral(void *context, std::size_t block) {
    const Radial<R> &job = *static_cast<const Radial<R> *>(context);
    for (Index group = 0; group < job.groups; ++group) {
        for (Index j = Index(block) * TILE_NODES; j < block_end(job.nodes, Index(block)); ++j) {
            R g[Radial<R>::NODE];
            gathered(job, group, j, g);
            const R re = job.multiplier[2 * j], im = job.multiplier[2 * j + 1];
            R *node = job.spectral + (group * job.nodes + j) * job.NODE;
            for (Index lane = 0; lane < job.ROWS; ++lane) {
                node[2 * lane] = g[2 * lane] * re - g[2 * lane + 1] * im;
                node[2 * lane + 1] = g[2 * lane] * im + g[2 * lane + 1] * re;
            }
        }
    }
}

// field = [field +] the second product / scale, on block `block`'s nodes.
template <class R>
void gather_field(void *context, std::size_t block) {
    const Radial<R> &job = *static_cast<const Radial<R> *>(context);
    for (Index group = 0; group < job.groups; ++group) {
        for (Index j = Index(block) * TILE_NODES; j < block_end(job.nodes, Index(block)); ++j) {
            R g[Radial<R>::NODE];
            gathered(job, group, j, g);
            for (Index lane = 0; lane < job.ROWS && group * job.ROWS + lane < job.rows; ++lane) {
                R *value = job.field + 2 * ((group * job.ROWS + lane) * job.nodes + j);
                const R re = g[2 * lane] / job.scale[j], im = g[2 * lane + 1] / job.scale[j];
                value[0] = job.increment ? value[0] + re : re;
                value[1] = job.increment ? value[1] + im : im;
            }
        }
    }
}

// The scratch of one width, grown to the largest node count's, never shrunk:
// every partial a gather reads is written by its product first, so nothing
// carries over between calls or chunks.
template <class R>
std::vector<R> &scratch() {
    static std::vector<R> held;
    return held;
}

std::mutex &calls() {
    static std::mutex held;  // one radial step at a time: the scratch is shared
    return held;
}

template <class R>
int run(Radial<R> &job) {
    const auto blocks = std::size_t(job.blocks), tiles = std::size_t(job.tiles);
    const struct {
        nlse::pool::Task task;
        std::size_t count;
    } passes[] = {{tile<R, Product::FIRST>, tiles},
                  {gather_spectral<R>, blocks},
                  {tile<R, Product::SECOND>, tiles},
                  {gather_field<R>, blocks}};
    for (const auto &pass : passes) {
        if (nlse::pool::parallel_for(pass.count, pass.task, &job) != 0) {
            return NLSE_CPU_NO_THREADS;
        } else {
            continue;
        }
    }
    return NLSE_CPU_OK;
}

Index tile_count(Index nodes) {
    const Index blocks = (nodes + TILE_NODES - 1) / TILE_NODES;
    return blocks * (blocks + 1) / 2;
}

template <class R>
int radial_multiply(R *field, size_t rows, size_t nodes, const R *packed, const R *scale,
                    const R *multiplier, int increment) {
    if (field == nullptr || packed == nullptr || scale == nullptr ||
        multiplier == nullptr || rows == 0 || nodes == 0) {
        return NLSE_CPU_BAD_ARGUMENT;
    } else {
        try {
            const std::lock_guard<std::mutex> lock(calls());
            constexpr Index NODE = Radial<R>::NODE;
            constexpr Index CHUNK_ROWS = CHUNK_GROUPS * Radial<R>::ROWS;
            Radial<R> job{nullptr, packed, scale, multiplier, 0, Index(nodes), 0, 0, 0,
                          increment != 0, nullptr, nullptr, nullptr};
            job.blocks = (job.nodes + TILE_NODES - 1) / TILE_NODES;
            job.tiles = tile_count(job.nodes);
            const Index groups =
                std::min(CHUNK_GROUPS, (Index(rows) + job.ROWS - 1) / job.ROWS);
            const Index partials = groups * job.blocks * job.blocks * TILE_NODES * NODE;
            const Index inputs = job.tiles * 2 * TILE_NODES * NODE;
            const auto span = std::size_t(partials + inputs + groups * job.nodes * NODE);
            std::vector<R> &held = scratch<R>();
            if (held.size() < span) {
                std::vector<R>().swap(held);  // freed before the larger one is made
                held.resize(span);
            }
            job.partials = held.data();
            job.inputs = job.partials + partials;
            job.spectral = job.inputs + inputs;
            int status = NLSE_CPU_OK;
            for (Index first = 0; first < Index(rows) && status == NLSE_CPU_OK;
                 first += CHUNK_ROWS) {
                job.field = field + 2 * first * job.nodes;
                job.rows = std::min(CHUNK_ROWS, Index(rows) - first);
                job.groups = (job.rows + job.ROWS - 1) / job.ROWS;
                status = run(job);
            }
            return status;
        } catch (const std::exception &) {
            return NLSE_CPU_NO_THREADS;  // the scratch could not grow
        }
    }
}

// T's upper triangle in tiles of TILE_NODES^2, tile_blocks' order, each row by
// row, TILE_NODES apart; the entries past the nodes zero.
template <class R>
int radial_pack(const R *matrix, size_t nodes, R *packed) {
    if (matrix == nullptr || packed == nullptr || nodes == 0) {
        return NLSE_CPU_BAD_ARGUMENT;
    } else {
        const Index n = Index(nodes), blocks = (n + TILE_NODES - 1) / TILE_NODES;
        std::fill(packed, packed + tile_count(n) * TILE_ENTRIES, R(0));
        for (Index t = 0; t < tile_count(n); ++t) {
            Index I, J;
            tile_blocks(blocks, t, I, J);
            for (Index i = I * TILE_NODES; i < block_end(n, I); ++i) {
                std::copy(matrix + i * n + J * TILE_NODES, matrix + i * n + block_end(n, J),
                          packed + t * TILE_ENTRIES + (i - I * TILE_NODES) * TILE_NODES);
            }
        }
        return NLSE_CPU_OK;
    }
}

}  // namespace

extern "C" {

size_t nlse_cpu_radial_packed_size(size_t nodes) {
    return size_t(tile_count(Index(nodes)) * TILE_ENTRIES);
}
int nlse_cpu_radial_pack_c64(const float *matrix, size_t nodes, float *packed) {
    return radial_pack(matrix, nodes, packed);
}
int nlse_cpu_radial_pack_c128(const double *matrix, size_t nodes, double *packed) {
    return radial_pack(matrix, nodes, packed);
}
int nlse_cpu_radial_multiply_c64(float *field, size_t rows, size_t nodes,
                                 const float *packed, const float *scale,
                                 const float *multiplier, int increment) {
    return radial_multiply(field, rows, nodes, packed, scale, multiplier, increment);
}
int nlse_cpu_radial_multiply_c128(double *field, size_t rows, size_t nodes,
                                  const double *packed, const double *scale,
                                  const double *multiplier, int increment) {
    return radial_multiply(field, rows, nodes, packed, scale, multiplier, increment);
}

}  // extern "C"
