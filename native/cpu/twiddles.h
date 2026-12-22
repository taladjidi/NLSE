// The tables of the power-of-two transforms (kernels_transform.h): their
// twiddles, and a factor along the axis of the vectors in the order the forward
// transform leaves its frequencies in.
#pragma once

#include <cmath>
#include <cstddef>
#include <numbers>

#include "spectral.h"

namespace nlse::kernels {

// The frequency of row b of a bit-reversed transform, in turns.
inline double turns(std::size_t b) {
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

// The radix-4 butterflies' twiddles, 2 TWIDDLES Ts a block: a transform of n
// rows reads n / 4 blocks.
template <class T>
void fill_twiddles(T *twiddles, std::size_t blocks) {
    for (std::size_t b = 0; b < blocks; ++b) {
        for (std::size_t m = 0; m < TWIDDLES; ++m) {
            T *w = twiddles + 2 * (b * TWIDDLES + m);
            put_turn(w, w + 1, turns(b) / 4 * static_cast<double>(m + 1));
        }
    }
}

// Those before the level across `lanes`, split, nx of them.
template <class T>
void fill_lane_twiddles(T *twiddles, std::size_t nx, std::size_t lanes) {
    for (std::size_t v = 0; v < nx / lanes; ++v) {
        const std::size_t group = v / lanes * lanes, level = v % lanes;
        for (std::size_t lane = 0; lane < lanes; ++lane) {
            T *w = twiddles + 2 * v * lanes + lane;
            put_turn(w, w + lanes,
                     turns(group + lane) * static_cast<double>(level) /
                         static_cast<double>(lanes));
        }
    }
}

// `factor`'s nx values, in FFT order, in that of the transform's vectors, split,
// times scale.
template <class T>
void order_along_x(const T *factor, std::size_t nx, std::size_t lanes, T scale, T *out) {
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

}  // namespace nlse::kernels
