// The blocked split step (include/nlse_cpu_fft.h): three passes over the field
// on the core's pool, each task a share of rows or of bands of columns.
#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstring>

#include "kernels.h"
#include "nlse_cpu.h"
#include "nlse_cpu_fft.h"
#include "pool.h"

namespace {

using nlse::kernels::INCREMENT_WEIGHT;
using nlse::kernels::Scalars;
using nlse::kernels::table;

// complex64 steps by increment (B and its offsets), complex128 multiplies in
// place: the by_increment each width's entries hand blocked_step.
constexpr bool C64_BY_INCREMENT = true;
constexpr bool C128_BY_INCREMENT = false;

// blocked_step's NONLINEAR: the split step's third pass steps the nonlinear
// part, the linear step's leaves the rows as transformed back.
constexpr bool SPLIT_STEP = true;
constexpr bool LINEAR_STEP = false;

// What the linear entries hand blocked_step for the nonlinear step they skip:
// no potential, and the scalars dz, alpha, g, isat, none of them read.
constexpr int REAL_POTENTIAL = 0;
constexpr double UNREAD_SCALAR = 0.0;

template <class T>
struct Step {
    T *field;
    std::size_t ny, nx, rows, parts, tile;
    nlse_cpu_fft_plan *row_forward, *row_inverse, *column_forward, *column_inverse;
    T *scratch;
    std::size_t width;
    const T *row_factor, *column_factor, *potential;
    T *increment;        // the complex64 step's B, null for the product step
    const T *offset;     // its nx offsets, added to row_factor in the column pass
    bool complex_potential, streamed;
    Scalars<T> scalars;
    std::atomic<int> failed{0};  // set by a share whose transform failed
};

// Share k of `parts` of [0, n): cut on a multiple of `multiple`, the last cut n.
std::size_t cut(std::size_t n, std::size_t parts, std::size_t multiple, std::size_t k) {
    const std::size_t even = n * k / parts;
    return std::min(n, (even + multiple - 1) / multiple * multiple);
}

template <class T>
void transform(Step<T> &step, nlse_cpu_fft_plan *plan, T *row) {
    if (nlse_cpu_fft_execute(plan, row) != NLSE_CPU_FFT_OK) {
        step.failed.store(1, std::memory_order_relaxed);
    } else {
        return;
    }
}

// What the transforms run on: the increment B where there is one, else the field.
template <class T>
T *spectrum(const Step<T> &s) {
    return s.increment != nullptr ? s.increment : s.field;
}

// First pass: the forward transform of each row of share k, the field's own or,
// for the increment, of its copy into B, which leaves A for the third pass.
template <class T>
void forward_rows(void *context, std::size_t k) {
    auto &s = *static_cast<Step<T> *>(context);
    const std::size_t stop = cut(s.ny, s.parts, s.rows, k + 1);
    for (std::size_t r = cut(s.ny, s.parts, s.rows, k); r < stop; ++r) {
        T *row = spectrum(s) + 2 * r * s.nx;
        if (s.increment != nullptr) {
            std::memcpy(row, s.field + 2 * r * s.nx, 2 * s.nx * sizeof(T));
        } else {
            // the product step transforms the field in place
        }
        transform(s, s.row_forward, row);
    }
}

// Column j's factor along y: the row factor, plus the column's offset where the
// step is the increment's, M = (r[ky] + u[kx]) s[kx] (NLSE/solvers/nlse.py).
template <class T>
void multiply_column(const Step<T> &s, T *row, std::size_t column) {
    const auto &kernels = table<T>();
    if (s.offset != nullptr) {
        kernels.propagate_offset(row, s.row_factor, s.offset[2 * column],
                                 s.offset[2 * column + 1], 0, s.ny);
    } else {
        kernels.propagate(row, s.row_factor, 0, s.ny);
    }
}

// Second pass: bands of `rows` columns, share k taking every parts-th from band
// k, so the shares read neighbouring columns of the same rows at once. Each band
// is copied into k's scratch block as rows, transformed, multiplied by the factor
// along y, transformed back, and copied back multiplied by the factor along x.
template <class T>
void column_bands(void *context, std::size_t k) {
    auto &s = *static_cast<Step<T> *>(context);
    const auto &kernels = table<T>();
    T *block = s.scratch + 2 * k * s.rows * s.width;
    T *data = spectrum(s);
    for (std::size_t first = k * s.rows; first < s.nx; first += s.parts * s.rows) {
        const std::size_t columns = std::min(s.rows, s.nx - first);
        kernels.gather_columns(data, s.nx, s.ny, first, block, columns, s.width, s.tile);
        for (std::size_t j = 0; j < columns; ++j) {
            T *row = block + 2 * j * s.width;
            transform(s, s.column_forward, row);
            multiply_column(s, row, first + j);
            transform(s, s.column_inverse, row);
        }
        kernels.scatter_columns(block, columns, s.width, s.column_factor, data, s.nx,
                                s.ny, first, s.streamed);
    }
}

// Third pass: share k's rows, `rows` at a time, transformed back and added to
// the field's where they are the increment's; the split step (NONLINEAR) then
// steps them by the nonlinear kernel, the linear step leaves them so.
template <class T, bool NONLINEAR>
void inverse_rows(void *context, std::size_t k) {
    auto &s = *static_cast<Step<T> *>(context);
    const auto &kernels = table<T>();
    const std::size_t stop = cut(s.ny, s.parts, s.rows, k + 1);
    for (std::size_t first = cut(s.ny, s.parts, s.rows, k); first < stop; first += s.rows) {
        const std::size_t last = std::min(first + s.rows, stop);
        for (std::size_t r = first; r < last; ++r) {
            transform(s, s.row_inverse, spectrum(s) + 2 * r * s.nx);
        }
        if (s.increment != nullptr) {
            kernels.axpy(s.field, s.field, static_cast<T>(INCREMENT_WEIGHT), s.increment,
                         first * s.nx, last * s.nx);
        } else {
            // the product step's rows are the field's already
        }
        if constexpr (NONLINEAR) {
            kernels.step(s.field, s.potential, s.complex_potential, s.scalars,
                         first * s.nx, last * s.nx);
        } else {
            // the linear step ends with the linear part
        }
    }
}

// The three passes on the field, the third stepping the nonlinear part where
// NONLINEAR; the linear step (NONLINEAR false) reads no potential nor scalars.
template <class T, bool NONLINEAR>
int blocked_step(T *field, std::size_t ny, std::size_t nx, std::size_t rows,
                 std::size_t parts, std::size_t tile, nlse_cpu_fft_plan *row_forward,
                 nlse_cpu_fft_plan *row_inverse, nlse_cpu_fft_plan *column_forward,
                 nlse_cpu_fft_plan *column_inverse, T *scratch, std::size_t width,
                 const T *row_factor, const T *column_factor, const T *potential,
                 T *increment, const T *offset, bool by_increment, int complex_potential,
                 int streamed, double dz, double alpha, double g, double isat) {
    if (field == nullptr || scratch == nullptr || row_factor == nullptr ||
        column_factor == nullptr || row_forward == nullptr || row_inverse == nullptr ||
        column_forward == nullptr || column_inverse == nullptr || rows == 0 ||
        parts == 0 || tile == 0 || width < ny || (increment != nullptr) != by_increment ||
        (offset != nullptr) != by_increment) {
        return NLSE_CPU_BAD_ARGUMENT;
    } else {
        Step<T> s{field,          ny,          nx,
                  rows,           parts,       tile,
                  row_forward,    row_inverse, column_forward,
                  column_inverse, scratch,     width,
                  row_factor,     column_factor, potential,
                  increment,      offset,
                  complex_potential != 0, streamed != 0,
                  nlse::kernels::at_width<T>(dz, alpha, g, isat)};
        for (nlse::pool::Task pass :
             {forward_rows<T>, column_bands<T>, inverse_rows<T, NONLINEAR>}) {
            if (nlse::pool::parallel_for(parts, pass, &s) != 0) {
                return NLSE_CPU_NO_THREADS;
            } else if (s.failed.load(std::memory_order_relaxed) != 0) {
                return NLSE_CPU_TRANSFORM_FAILED;
            } else {
                continue;
            }
        }
        return NLSE_CPU_OK;
    }
}

}  // namespace

extern "C" {

int nlse_cpu_blocked_streams(void) {
#if defined(__x86_64__)  // as store_streamed (kernels_simd.h): movnti is x86-64's
    return 1;
#else
    return 0;
#endif
}

int nlse_cpu_blocked_step_c64(float *field, size_t ny, size_t nx, size_t rows,
                              size_t parts, size_t tile, nlse_cpu_fft_plan *row_forward,
                              nlse_cpu_fft_plan *row_inverse,
                              nlse_cpu_fft_plan *column_forward,
                              nlse_cpu_fft_plan *column_inverse, float *scratch,
                              size_t width, const float *row_factor,
                              const float *column_factor, const float *potential,
                              float *increment, const float *offset,
                              int complex_potential, int streamed, double dz,
                              double alpha, double g, double isat) {
    return blocked_step<float, SPLIT_STEP>(
        field, ny, nx, rows, parts, tile, row_forward, row_inverse, column_forward,
        column_inverse, scratch, width, row_factor, column_factor, potential, increment,
        offset, C64_BY_INCREMENT, complex_potential, streamed, dz, alpha, g, isat);
}

int nlse_cpu_blocked_step_c128(double *field, size_t ny, size_t nx, size_t rows,
                               size_t parts, size_t tile, nlse_cpu_fft_plan *row_forward,
                               nlse_cpu_fft_plan *row_inverse,
                               nlse_cpu_fft_plan *column_forward,
                               nlse_cpu_fft_plan *column_inverse, double *scratch,
                               size_t width, const double *row_factor,
                               const double *column_factor, const double *potential,
                               double *increment, const double *offset,
                               int complex_potential, int streamed, double dz,
                               double alpha, double g, double isat) {
    return blocked_step<double, SPLIT_STEP>(
        field, ny, nx, rows, parts, tile, row_forward, row_inverse, column_forward,
        column_inverse, scratch, width, row_factor, column_factor, potential, increment,
        offset, C128_BY_INCREMENT, complex_potential, streamed, dz, alpha, g, isat);
}

int nlse_cpu_blocked_linear_c64(float *field, size_t ny, size_t nx, size_t rows,
                                size_t parts, size_t tile, nlse_cpu_fft_plan *row_forward,
                                nlse_cpu_fft_plan *row_inverse,
                                nlse_cpu_fft_plan *column_forward,
                                nlse_cpu_fft_plan *column_inverse, float *scratch,
                                size_t width, const float *row_factor,
                                const float *column_factor, float *increment,
                                const float *offset, int streamed) {
    return blocked_step<float, LINEAR_STEP>(
        field, ny, nx, rows, parts, tile, row_forward, row_inverse, column_forward,
        column_inverse, scratch, width, row_factor, column_factor, nullptr, increment,
        offset, C64_BY_INCREMENT, REAL_POTENTIAL, streamed, UNREAD_SCALAR, UNREAD_SCALAR,
        UNREAD_SCALAR, UNREAD_SCALAR);
}

int nlse_cpu_blocked_linear_c128(double *field, size_t ny, size_t nx, size_t rows,
                                 size_t parts, size_t tile,
                                 nlse_cpu_fft_plan *row_forward,
                                 nlse_cpu_fft_plan *row_inverse,
                                 nlse_cpu_fft_plan *column_forward,
                                 nlse_cpu_fft_plan *column_inverse, double *scratch,
                                 size_t width, const double *row_factor,
                                 const double *column_factor, double *increment,
                                 const double *offset, int streamed) {
    return blocked_step<double, LINEAR_STEP>(
        field, ny, nx, rows, parts, tile, row_forward, row_inverse, column_forward,
        column_inverse, scratch, width, row_factor, column_factor, nullptr, increment,
        offset, C128_BY_INCREMENT, REAL_POTENTIAL, streamed, UNREAD_SCALAR, UNREAD_SCALAR,
        UNREAD_SCALAR, UNREAD_SCALAR);
}

}  // extern "C"
