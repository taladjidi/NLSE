// Vectors stepped together, for kernels whose chain of dependent operations
// outlasts what one vector gives the FMA units to do.
#pragma once

#include <cstddef>
#include <type_traits>

#include "kernels_simd.h"

namespace nlse::kernels::NLSE_ISA {

// Two Fs as one: each operation runs on both before the next, and gives every
// lane the bits F gives it. F is a vector, or a Twin itself (four vectors).
template <class F>
struct Twin {
    using Scalar = typename F::Scalar;
    static constexpr std::size_t lanes = 2 * F::lanes;
    // A comparison's result, F's own type for it twice.
    struct Mask {
        decltype(F{} < F{}) lo, hi;
        friend Mask operator|(Mask a, Mask b) { return {a.lo | b.lo, a.hi | b.hi}; }
        friend bool any(Mask a) { return any(a.lo) || any(a.hi); }
        friend Twin select(Mask m, Twin yes, Twin no) {
            return {select(m.lo, yes.lo, no.lo), select(m.hi, yes.hi, no.hi)};
        }
    };
    F lo, hi;
    Twin() = default;
    Twin(F low, F high) : lo(low), hi(high) {}
    Twin(Scalar x) : lo(x), hi(x) {}
    friend Twin operator+(Twin a, Twin b) { return {a.lo + b.lo, a.hi + b.hi}; }
    friend Twin operator-(Twin a, Twin b) { return {a.lo - b.lo, a.hi - b.hi}; }
    friend Twin operator*(Twin a, Twin b) { return {a.lo * b.lo, a.hi * b.hi}; }
    friend Twin operator/(Twin a, Twin b) { return {a.lo / b.lo, a.hi / b.hi}; }
    friend Twin operator-(Twin a) { return {-a.lo, -a.hi}; }
    friend Twin mad(Twin a, Twin b, Twin c) {
        return {mad(a.lo, b.lo, c.lo), mad(a.hi, b.hi, c.hi)};
    }
    friend Twin nmad(Twin a, Twin b, Twin c) {
        return {nmad(a.lo, b.lo, c.lo), nmad(a.hi, b.hi, c.hi)};
    }
    friend Twin min(Twin a, Twin b) { return {min(a.lo, b.lo), min(a.hi, b.hi)}; }
    friend Twin max(Twin a, Twin b) { return {max(a.lo, b.lo), max(a.hi, b.hi)}; }
    friend Twin sqrt(Twin a) { return {sqrt(a.lo), sqrt(a.hi)}; }
    friend Twin rint(Twin a) { return {rint(a.lo), rint(a.hi)}; }
    friend Twin floor(Twin a) { return {floor(a.lo), floor(a.hi)}; }
    friend Twin two_pow(Twin a) { return {two_pow(a.lo), two_pow(a.hi)}; }
    friend void quarter_turns(Twin &re, Twin &im, Twin k) {
        quarter_turns(re.lo, im.lo, k.lo);
        quarter_turns(re.hi, im.hi, k.hi);
    }
    friend Mask operator<(Twin a, Twin b) { return {a.lo < b.lo, a.hi < b.hi}; }
    friend Mask operator>(Twin a, Twin b) { return {a.lo > b.lo, a.hi > b.hi}; }
    friend Mask operator>=(Twin a, Twin b) { return {a.lo >= b.lo, a.hi >= b.hi}; }
    friend Mask operator!=(Twin a, Twin b) { return {a.lo != b.lo, a.hi != b.hi}; }
    friend void load_complex(const Scalar *p, Twin &re, Twin &im) {
        load_complex(p, re.lo, im.lo);
        load_complex(p + 2 * F::lanes, re.hi, im.hi);
    }
    friend void store_complex(Scalar *p, Twin re, Twin im) {
        store_complex(p, re.lo, im.lo);
        store_complex(p + 2 * F::lanes, re.hi, im.hi);
    }
};

// F::lanes elements from p, F a vector or a Twin.
template <class F>
F load_as(const typename F::Scalar *p) {
    if constexpr (std::is_same_v<decltype(load(p)), F>) {
        return load(p);
    } else {
        using Half = decltype(F::lo);
        return {load_as<Half>(p), load_as<Half>(p + Half::lanes)};
    }
}

// F::lanes complex elements split by vector, each vector's reals before its
// imaginary parts, F a vector or a Twin.
template <class F>
void load_split(const typename F::Scalar *p, F &re, F &im) {
    if constexpr (std::is_same_v<decltype(load(p)), F>) {
        re = load(p);
        im = load(p + F::lanes);
    } else {
        load_split(p, re.lo, im.lo);
        load_split(p + F::lanes, re.hi, im.hi);
    }
}

template <class F>
void store_split(typename F::Scalar *p, F re, F im) {
    if constexpr (std::is_same_v<decltype(load(p)), F>) {
        store(p, re);
        store(p + F::lanes, im);
    } else {
        store_split(p, re.lo, im.lo);
        store_split(p + F::lanes, re.hi, im.hi);
    }
}

// F::lanes copies of a vector, F itself or a Twin.
template <class F, class V>
F spread(V x) {
    if constexpr (std::is_same_v<V, F>) {
        return x;
    } else {
        using Half = decltype(F::lo);
        return {spread<Half>(x), spread<Half>(x)};
    }
}

}  // namespace nlse::kernels::NLSE_ISA
