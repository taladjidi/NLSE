// The tables of the power-of-two transforms (kernels_transform.h): their
// twiddles, and a factor along the axis of the vectors in the order the forward
// transform leaves its frequencies in.
#pragma once

#include <cmath>
#include <cstddef>
#include <limits>
#include <numbers>
#include <type_traits>

#include "spectral.h"

namespace nlse::kernels {

// What a point's modulus error costs against its distance from the exact one
// when put_turns rounds it: at 10 the excess of a butterfly falls 4 times, and
// the twiddles' own error grows from 2.1e-8 to 3.1e-8.
constexpr double EXCESS_WEIGHT = 10;
constexpr double BEYOND_ONE = 2;  // past any sine: the direction of nextafter

// The frequency of row b of a bit-reversed transform, in turns.
inline double turns(std::size_t b) {
    double sum = 0, weight = 0.5;
    for (; b != 0; b /= 2, weight /= 2) sum += static_cast<double>(b % 2) * weight;
    return sum;
}

// exp(-2 pi i turn), and it in T: x + iy, |x + iy|^2 = 1 + excess.
template <class T>
struct Turn {
    double cosine, sine;
    T x, y;
    explicit Turn(double turn)
        : cosine(std::cos(-2 * std::numbers::pi * turn)),
          sine(std::sin(-2 * std::numbers::pi * turn)), x(static_cast<T>(cosine)),
          y(static_cast<T>(sine)) {}
    double excess() const {
        return static_cast<double>(x) * x + static_cast<double>(y) * y - 1;
    }
    double distance() const {
        return (x - cosine) * (x - cosine) + (y - sine) * (y - sine);
    }
};

// `at` moved to the neighbour in T that brings excess + rest nearest 0.
template <class T>
Turn<T> balanced(const Turn<T> &at, double rest) {
    const T up = static_cast<T>(BEYOND_ONE), down = static_cast<T>(-BEYOND_ONE);
    const T xs[] = {at.x, std::nextafter(at.x, up), std::nextafter(at.x, down)};
    const T ys[] = {at.y, std::nextafter(at.y, up), std::nextafter(at.y, down)};
    Turn<T> best = at, tried = at;
    double least = std::numeric_limits<double>::infinity();
    for (const T x : xs) {
        for (const T y : ys) {
            tried.x = x;
            tried.y = y;
            const double sum = tried.excess() + rest;
            const double cost = EXCESS_WEIGHT * sum * sum + tried.distance();
            if (cost < least) {
                least = cost;
                best = tried;
            }
        }
    }
    return best;
}

// The twiddles exp(-2 pi i m turn), m = 1..count, of one butterfly, `step` Ts
// apart, the imaginary parts `split` Ts after the real ones. In float32 they are
// rounded for the sum of their excesses to cancel, or a run's norm drifts
// ("Twiddles that keep the norm", docs/optimization-log.md).
template <class T>
void put_turns(T *twiddles, std::size_t count, std::size_t step, std::size_t split, double turn) {
    double sum = 0;
    for (std::size_t m = 1; m <= count; ++m) {
        sum += Turn<T>(turn * static_cast<double>(m)).excess();
    }
    for (std::size_t m = 1; m <= count; ++m) {
        Turn<T> w(turn * static_cast<double>(m));
        if constexpr (std::is_same_v<T, float>) {
            const double rest = sum - w.excess();
            w = balanced(w, rest);
            sum = rest + w.excess();
        }
        twiddles[(m - 1) * step] = w.x;
        twiddles[(m - 1) * step + split] = w.y;
    }
}

// The radix-4 butterflies' twiddles, 2 TWIDDLES Ts a block: a transform of n
// rows reads n / 4 blocks.
template <class T>
void fill_twiddles(T *twiddles, std::size_t blocks) {
    for (std::size_t b = 0; b < blocks; ++b) {
        put_turns(twiddles + 2 * TWIDDLES * b, TWIDDLES, 2, 1, turns(b) / 4);
    }
}

// Those before the level across `lanes`, split, nx of them: 1 on the first
// vector of each group.
template <class T>
void fill_lane_twiddles(T *twiddles, std::size_t nx, std::size_t lanes) {
    for (std::size_t group = 0; group < nx / lanes; group += lanes) {
        for (std::size_t lane = 0; lane < lanes; ++lane) {
            T *w = twiddles + 2 * group * lanes + lane;
            w[0] = 1;
            w[lanes] = 0;
            put_turns(w + 2 * lanes, lanes - 1, 2 * lanes, lanes,
                      turns(group + lane) / static_cast<double>(lanes));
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
