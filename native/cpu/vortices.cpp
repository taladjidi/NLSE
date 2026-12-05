// The vortices of include/nlse_cpu.h: the windings and box mask of
// NLSE/kernels/shared_source/vortices.h, which the GPU backends compile, on
// the library's pool. A task keeps its windings on its stack and takes slots
// for them in the list with one atomic add per HELD of them: no scratch.
#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>

#include "kernels.h"
#include "nlse_cpu.h"
#include "pool.h"

namespace {

using nlse::kernels::SPAN;

// A plaquette's corners, kernels/vortices.py CORNERS, and a row's floats: each
// corner a complex value, interleaved.
constexpr std::size_t CORNERS = 4;
constexpr std::size_t CORNER_FLOATS = 2 * CORNERS;

// Windings a task holds before it takes their slots: 19 KiB of its stack at
// complex128, the corners' 16 included.
constexpr std::size_t HELD = 256;

template <class R>
struct Vortices {
    const R *field;  // interleaved (re, im)
    const double *threshold;
    std::size_t rows, cols, half_rows, half_cols, plaquettes, capacity;
    std::int32_t *found;
    R *corners;  // 4 interleaved corners a row of found
    std::atomic<std::size_t> count;
};

// vortices.h's vortex_crossing: products compared, never subtracted.
template <class R>
int crossing(const R *a, const R *b) {
    if (a[1] <= 0 && b[1] > 0 && a[0] * b[1] > a[1] * b[0]) {
        return 1;
    } else if (b[1] <= 0 && a[1] > 0 && a[0] * b[1] < a[1] * b[0]) {
        return -1;
    } else {
        return 0;
    }
}

// Whether |A|^2 summed in R over the box about plaquette (r, c) of plane P
// reaches least, row by row as vortices.h's.
template <class R>
bool bright(const Vortices<R> &v, const R *P, std::size_t r, std::size_t c, R least) {
    R sum = 0;
    std::size_t row = (r + 1 + v.rows - v.half_rows) % v.rows;
    std::size_t first = (c + 1 + v.cols - v.half_cols) % v.cols;
    for (std::size_t i = 0; i < 2 * v.half_rows && !(sum >= least); ++i) {
        for (std::size_t j = 0, col = first; j < 2 * v.half_cols; ++j) {
            const R *e = P + 2 * (row * v.cols + col);
            sum += e[0] * e[0] + e[1] * e[1];
            col = col + 1 == v.cols ? 0 : col + 1;
        }
        row = row + 1 == v.rows ? 0 : row + 1;
    }
    return sum >= least;
}

// Write n held rows at the slots they take; those past capacity only count.
template <class R>
void flush(Vortices<R> &v, const std::int32_t (*held)[NLSE_CPU_VORTEX_COLUMNS],
           const R (*corners)[CORNER_FLOATS], std::size_t n) {
    std::size_t slot = v.count.fetch_add(n, std::memory_order_relaxed);
    for (std::size_t k = 0; k < n && slot + k < v.capacity; ++k) {
        std::copy(held[k], held[k] + NLSE_CPU_VORTEX_COLUMNS,
                  v.found + NLSE_CPU_VORTEX_COLUMNS * (slot + k));
        std::copy(corners[k], corners[k] + CORNER_FLOATS,
                  v.corners + CORNER_FLOATS * (slot + k));
    }
}

template <class R>
void vortices_task(void *context, std::size_t index) {
    Vortices<R> &v = *static_cast<Vortices<R> *>(context);
    std::size_t plane_size = v.rows * v.cols;
    std::size_t start = index * SPAN, stop = std::min(start + SPAN, v.plaquettes);
    std::int32_t held[HELD][NLSE_CPU_VORTEX_COLUMNS];
    R corners[HELD][CORNER_FLOATS];
    std::size_t n = 0;
    for (std::size_t id = start; id < stop; ++id) {
        std::size_t plane = id / plane_size, plaquette = id % plane_size;
        std::size_t r = plaquette / v.cols, c = plaquette % v.cols;
        std::size_t below = r + 1 == v.rows ? 0 : r + 1;
        std::size_t right = c + 1 == v.cols ? 0 : c + 1;
        const R *P = v.field + 2 * plane * plane_size;
        const R *a = P + 2 * (r * v.cols + c), *b = P + 2 * (r * v.cols + right);
        const R *d = P + 2 * (below * v.cols + right), *e = P + 2 * (below * v.cols + c);
        int winding = crossing(a, b) + crossing(b, d) + crossing(d, e) + crossing(e, a);
        R least = static_cast<R>(v.threshold[plane]);
        if (winding != 0 && (least <= 0 || bright(v, P, r, c, least))) {
            held[n][NLSE_CPU_VORTEX_PLANE] = static_cast<std::int32_t>(plane);
            held[n][NLSE_CPU_VORTEX_PLAQUETTE] = static_cast<std::int32_t>(plaquette);
            held[n][NLSE_CPU_VORTEX_CHARGE] = winding;
            const R *path[CORNERS] = {a, b, d, e};
            for (std::size_t k = 0; k < CORNERS; ++k) {
                std::copy(path[k], path[k] + 2, corners[n] + 2 * k);
            }
            if (++n == HELD) {
                flush(v, held, corners, n);
                n = 0;
            }
        }
    }
    if (n != 0) {
        flush(v, held, corners, n);
    }
}

template <class R>
int plaquette_vortices(const R *field, const double *threshold, std::size_t planes,
                       std::size_t rows, std::size_t cols, std::size_t half_rows,
                       std::size_t half_cols, std::int32_t *found, R *corners,
                       std::size_t capacity, std::size_t *count) {
    std::size_t plaquettes = planes * rows * cols;
    if (field == nullptr || threshold == nullptr || found == nullptr ||
        corners == nullptr || count == nullptr) {
        return NLSE_CPU_BAD_ARGUMENT;
    } else if (rows < 2 || cols < 2 || half_rows < 1 || 2 * half_rows > rows ||
               half_cols < 1 || 2 * half_cols > cols ||
               plaquettes / rows / cols != planes || plaquettes > INT32_MAX) {
        return NLSE_CPU_BAD_ARGUMENT;
    } else {
        Vortices<R> v{field,     threshold,  rows,     cols,  half_rows,
                      half_cols, plaquettes, capacity, found, corners, {0}};
        std::size_t tasks = plaquettes / SPAN + (plaquettes % SPAN != 0);
        int status = nlse::pool::parallel_for(tasks, vortices_task<R>, &v);
        *count = v.count.load();
        return status == 0 ? NLSE_CPU_OK : NLSE_CPU_NO_THREADS;
    }
}

}  // namespace

extern "C" {

int nlse_cpu_plaquette_vortices_c64(const float *field, const double *threshold,
                                    size_t planes, size_t rows, size_t cols,
                                    size_t half_rows, size_t half_cols,
                                    int32_t *found, float *corners, size_t capacity,
                                    size_t *count) {
    return plaquette_vortices(field, threshold, planes, rows, cols, half_rows,
                              half_cols, found, corners, capacity, count);
}
int nlse_cpu_plaquette_vortices_c128(const double *field, const double *threshold,
                                     size_t planes, size_t rows, size_t cols,
                                     size_t half_rows, size_t half_cols,
                                     int32_t *found, double *corners,
                                     size_t capacity, size_t *count) {
    return plaquette_vortices(field, threshold, planes, rows, cols, half_rows,
                              half_cols, found, corners, capacity, count);
}

}  // extern "C"
