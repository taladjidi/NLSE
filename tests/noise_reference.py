"""DDGPE's noise generator in numpy: the oracle each backend's kernel equals bit for bit.

Philox4x32-10 (Salmon et al., "Parallel random numbers: as easy as 1, 2, 3",
SC'11) at counter (pair, pair >> 32, draw, draw >> 32) and key (seed, seed >> 32);
each pair of output words becomes one complex normal by Box-Muller, with a log, a
square root and a sine and cosine of + and * only, as native/cpu/noise.cpp
computes them.
"""

import numpy as np

# Philox4x32's multipliers and Weyl key increments (Random123's philox.h).
PHILOX_M0 = np.uint64(0xD2511F53)
PHILOX_M1 = np.uint64(0xCD9E8D57)
PHILOX_W0 = 0x9E3779B9
PHILOX_W1 = 0xBB67AE85
PHILOX_ROUNDS = 10
WORD_MASK = 0xFFFFFFFF
WORD_BITS = 32
F = np.float32
# The uniform: a word's top 24 bits, plus one, in steps of 2**-24, so u is in (0, 1].
UNIT_DROPPED_BITS = 8
UNIT_STEP = 2.0**-24
# Cephes' logf (cephes/single/logf.c): the mantissa is folded into
# [sqrt(1/2), sqrt(2)), a polynomial in x = m - 1 of these coefficients from the
# highest power down, and ln 2 split in a high part exact in float32 and a low one.
LOG_SQRT_HALF = 0.707106781186547524
LOG_POLYNOMIAL = (
    7.0376836292e-2,
    -1.1514610310e-1,
    1.1676998740e-1,
    -1.2420140846e-1,
    1.4249322787e-1,
    -1.6668057665e-1,
    2.0000714765e-1,
    -2.4999993993e-1,
    3.3333331174e-1,
)
LN2_HIGH = 0.693359375
LN2_LOW = -2.12194440e-4
# float32's layout: u = m 2**e with m in [1/2, 1) keeps u's mantissa bits under
# the exponent bits of 1/2, and e is the biased exponent less 126.
MANTISSA_BITS = 23
MANTISSA_MASK = (1 << MANTISSA_BITS) - 1
HALF_EXPONENT = 0x3F000000  # the bits of 0.5
EXPONENT_OFFSET = 126
# 1/sqrt v from the bit-level first guess (Lomont, "Fast inverse square root",
# 2003), then Newton steps; three reach float32's last bit.
INVERSE_ROOT_MAGIC = 0x5F3759DF
NEWTON_STEPS = 3
# Newton's step y (3/2 - (v/2) y**2) towards 1/sqrt v (Lomont, 2003).
NEWTON_HALF = 0.5
NEWTON_THREE_HALVES = 1.5
# The 1/2 of ln(1 + x) = x - x**2/2 + ... and of cos a = 1 - a**2/2 + ...
TAYLOR_HALF = 0.5
# Box-Muller's radius sqrt(-2 ln u) (Box and Muller, 1958).
RADIUS_LOG_FACTOR = -2.0
# The angle: 24 bits, 2**22 per quarter turn, so one step is (pi / 2) / 2**22 rad.
QUADRANT_BITS = 22
HALF_QUADRANT = 1 << (QUADRANT_BITS - 1)
QUADRANT_MASK = 3  # four quadrants, two bits
ANGLE_STEP = 3.7450702e-07  # rad, (pi / 2) / 2**22 rounded to float32
# Cephes' sinf and cosf (cephes/single/sinf.c) on [-pi/4, pi/4], in z = a**2,
# from the highest power down.
SIN_POLYNOMIAL = (-1.9515295891e-4, 8.3321608736e-3, -1.6666654611e-1)
COS_POLYNOMIAL = (2.443315711809948e-5, -1.388731625493765e-3, 4.166664568298827e-2)
# Elements per pair of normals: Philox4x32's four words make two of them.
ELEMENTS_PER_PAIR = 2


def philox4x32(c0, c1, c2, c3, k0, k1):
    """Return Philox4x32-10's four words for uint32 counters and a two-word key.

    Args:
        c0 (array_like): The counter's first word, uint32 values.
        c1 (array_like): Its second word.
        c2 (array_like): Its third word.
        c3 (array_like): Its fourth word.
        k0 (int): The key's first word.
        k1 (int): The key's second word.

    Returns:
        tuple of np.ndarray: The four output words, uint32.
    """
    c0, c1, c2, c3 = (np.asarray(c, np.uint64) for c in (c0, c1, c2, c3))
    shift, mask = np.uint64(WORD_BITS), np.uint64(WORD_MASK)
    for _ in range(PHILOX_ROUNDS):
        p0 = PHILOX_M0 * c0
        p1 = PHILOX_M1 * c2
        c0, c1, c2, c3 = (
            (p1 >> shift) ^ c1 ^ np.uint64(k0),
            p1 & mask,
            (p0 >> shift) ^ c3 ^ np.uint64(k1),
            p0 & mask,
        )
        k0 = (k0 + PHILOX_W0) & WORD_MASK
        k1 = (k1 + PHILOX_W1) & WORD_MASK
    return tuple(c.astype(np.uint32) for c in (c0, c1, c2, c3))


def log_unit(u):
    """Return ln u for float32 u in (0, 1]: Cephes' logf without its range checks."""
    bits = u.view(np.uint32)
    e = (bits >> np.uint32(MANTISSA_BITS)).astype(np.int32) - np.int32(EXPONENT_OFFSET)
    m = ((bits & np.uint32(MANTISSA_MASK)) | np.uint32(HALF_EXPONENT)).view(np.float32)
    small = m < F(LOG_SQRT_HALF)
    e = np.where(small, e - np.int32(1), e)
    x = np.where(small, m + m - F(1.0), m - F(1.0))
    z = x * x
    y = F(LOG_POLYNOMIAL[0]) * x + F(LOG_POLYNOMIAL[1])
    for coefficient in LOG_POLYNOMIAL[2:]:
        y = y * x + F(coefficient)
    y = y * x * z
    fe = e.astype(np.float32)
    y = y + F(LN2_LOW) * fe
    y = y - F(TAYLOR_HALF) * z
    x = x + y
    return x + F(LN2_HIGH) * fe


def root(v):
    """Return sqrt v for float32 v >= 0: v times 1/sqrt v by three Newton steps."""
    y = (np.uint32(INVERSE_ROOT_MAGIC) - (v.view(np.uint32) >> np.uint32(1))).view(
        np.float32
    )
    h = F(NEWTON_HALF) * v
    for _ in range(NEWTON_STEPS):
        y = y * (F(NEWTON_THREE_HALVES) - h * y * y)
    return v * y


def complex_normal(x, y):
    """Return one standard complex normal per pair of words, as (real, imag) float32.

    Each quadrature is N(0, 1): the radius from x's top 24 bits, the angle from y's.
    """
    u = ((x >> np.uint32(UNIT_DROPPED_BITS)) + np.uint32(1)).astype(np.float32) * F(
        UNIT_STEP
    )
    r = root(F(RADIUS_LOG_FACTOR) * log_unit(u))
    t = (y >> np.uint32(UNIT_DROPPED_BITS)).astype(np.int32)
    shifted = t + np.int32(HALF_QUADRANT)
    quadrant = (shifted >> np.int32(QUADRANT_BITS)) & np.int32(QUADRANT_MASK)
    q = t - ((shifted >> np.int32(QUADRANT_BITS)) << np.int32(QUADRANT_BITS))
    a = q.astype(np.float32) * F(ANGLE_STEP)
    z = a * a
    s = F(SIN_POLYNOMIAL[0]) * z + F(SIN_POLYNOMIAL[1])
    s = s * z + F(SIN_POLYNOMIAL[2])
    s = s * z * a + a
    c = F(COS_POLYNOMIAL[0]) * z + F(COS_POLYNOMIAL[1])
    c = c * z + F(COS_POLYNOMIAL[2])
    c = c * z * z
    c = c - F(TAYLOR_HALF) * z
    c = c + F(1.0)
    turns = [quadrant == 0, quadrant == 1, quadrant == 2]
    cos = np.select(turns, [c, -s, -c], s)
    sin = np.select(turns, [s, c, -s], -c)
    return r * cos, r * sin


def normals(count, seed, draw):
    """Return the generator's first ``count`` complex normals, as (real, imag) float32.

    Element i takes the words of pair i // 2: the first two for an even i, the
    last two for an odd one.
    """
    pairs = (count + ELEMENTS_PER_PAIR - 1) // ELEMENTS_PER_PAIR
    pairs = np.arange(pairs, dtype=np.uint64)
    words = philox4x32(
        pairs & np.uint64(WORD_MASK),
        pairs >> np.uint64(WORD_BITS),
        draw & WORD_MASK,
        draw >> WORD_BITS,
        seed & WORD_MASK,
        seed >> WORD_BITS,
    )
    real = np.empty(count, np.float32)
    imag = np.empty(count, np.float32)
    real[0::ELEMENTS_PER_PAIR], imag[0::ELEMENTS_PER_PAIR] = complex_normal(
        words[0], words[1]
    )
    second = complex_normal(words[2], words[3])
    seconds = count // ELEMENTS_PER_PAIR
    real[1::ELEMENTS_PER_PAIR] = second[0][:seconds]
    imag[1::ELEMENTS_PER_PAIR] = second[1][:seconds]
    return real, imag


def add_noise(A, grid_rank, scales, seed, draw):
    """Return A plus its noise, at A's width, as every backend's kernel adds it.

    Args:
        A (np.ndarray): The field, complex64 or complex128.
        grid_rank (int): Number of grid axes, the last ones of A.
        scales (np.ndarray): One deviation per grid, of shape
            ``A.shape[:-grid_rank]``, or one per element, of A's shape.
        seed (int): The key, in [0, 2**64).
        draw (int): The draw's index, in [0, 2**64).

    Returns:
        np.ndarray: A new array.
    """
    width = A.real.dtype
    real, imag = normals(A.size, seed, draw)
    scale = np.asarray(scales, width)
    # A scale of A's own shape is a map: one deviation per element.
    if scale.shape != A.shape:
        scale = scale.reshape(scale.shape + (1,) * grid_rank)
    out = A.copy()
    out.real = A.real + scale * real.reshape(A.shape).astype(width)
    out.imag = A.imag + scale * imag.reshape(A.shape).astype(width)
    return out
