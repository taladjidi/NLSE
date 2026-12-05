"""Tests that classify_vortices sorts vortices as the dense reference does.

The reference is PhaseUtils' (branch fix/vortex-clustering, velocity.py):
every pair's distance at once, rule 1 until no dipole is left, then rule 2.
"""

import numpy as np
import pytest
from NLSE import VortexClusters, classify_vortices
from scipy.sparse import coo_array
from scipy.sparse.csgraph import connected_components

# Random sets: how many vortices, and how many sets of each size.
SIZES = (0, 1, 2, 3, 7, 40, 300)
SEEDS = range(20)
# Lattice sets put vortices on integer points of a small square, so equal
# distances, the ties the rules settle, are everywhere.
LATTICE = 6


def dense_reference(positions, charges):
    """Return the dipoles and the clusters (as sorted tuples) by dense distances."""
    n = len(charges)
    dist = np.hypot(
        positions[:, None, 0] - positions[None, :, 0],
        positions[:, None, 1] - positions[None, :, 1],
    )
    np.fill_diagonal(dist, np.inf)
    alive, found = np.arange(n), []
    while len(alive) > 1:
        d, q = dist[np.ix_(alive, alive)], charges[alive]
        nearest = d.min(axis=1)
        tied = (
            (d == nearest[:, None])
            & (d == nearest[None, :])
            & (q[:, None] * q[None, :] < 0)
        )
        used = np.zeros(len(alive), dtype=bool)
        pairs = []
        for i, j in np.argwhere(np.triu(tied, k=1)):
            if not (used[i] or used[j]):
                used[i] = used[j] = True
                pairs.append((i, j))
        if not pairs:
            break
        pairs = np.array(pairs)
        found.extend(alive[pairs].tolist())
        alive = np.delete(alive, pairs.ravel())
    d, q = dist[np.ix_(alive, alive)], charges[alive]
    same = q[:, None] * q[None, :] > 0
    opposite = np.where(same, np.inf, d).min(axis=1, initial=np.inf)
    linked = same & (d < np.minimum(opposite[:, None], opposite[None, :]))
    i, j = np.nonzero(np.triu(linked, k=1))
    graph = coo_array((np.ones(len(i)), (i, j)), shape=(len(alive),) * 2)
    count, label = (
        connected_components(graph, directed=False) if len(alive) else (0, [])
    )
    clusters = {tuple(alive[np.asarray(label) == c].tolist()) for c in range(count)}
    return np.array(found, dtype=np.int64).reshape(-1, 2), clusters


def assert_as_reference(positions, charges):
    """classify_vortices gives the reference's dipoles, in order, and clusters."""
    got = classify_vortices(positions, charges)
    dipoles, clusters = dense_reference(
        np.asarray(positions, float), np.asarray(charges)
    )
    assert isinstance(got, VortexClusters)
    np.testing.assert_array_equal(got.dipoles, dipoles)
    assert {tuple(c.tolist()) for c in got.clusters} == clusters
    assert [c[0] for c in got.clusters] == sorted(c[0] for c in got.clusters)
    every = np.concatenate([got.dipoles.ravel(), *got.clusters]).astype(np.int64)
    np.testing.assert_array_equal(np.sort(every), np.arange(len(charges)))


@pytest.mark.parametrize("size", SIZES)
def test_random_sets_are_the_reference_s(size):
    """Uniform random positions and charges."""
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        assert_as_reference(rng.random((size, 2)), rng.choice([-1, 1], size))


@pytest.mark.parametrize("size", SIZES)
def test_lattice_sets_settle_ties_as_the_reference(size):
    """Integer positions, some shared: equal distances throughout."""
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        points = rng.integers(0, LATTICE, (size, 2)).astype(float)
        assert_as_reference(points, rng.choice([-1, 1], size))


def test_a_square_of_four_pairs_the_lowest_indices():
    """Each vortex is as near two opposite ones: the lowest indices pair first."""
    got = classify_vortices([(0, 0), (1, 1), (1, 0), (0, 1)], [1, 1, -1, -1])
    np.testing.assert_array_equal(got.dipoles, [[0, 2], [1, 3]])
    assert got.clusters == ()


def test_a_pair_as_far_as_an_opposite_one_is_not_linked():
    """(0, 0) and (0, 5) are 5 apart, and 5 from (-5, 0): no link, no dipole."""
    got = classify_vortices([(0, 0), (0, 5), (-5, 0), (-5, 1)], [1, 1, -1, -1])
    assert got.dipoles.shape == (0, 2)
    assert [c.tolist() for c in got.clusters] == [[0], [1], [2, 3]]


def test_a_tied_opposite_neighbour_is_a_nearest_neighbour():
    """Vortex 4 is 1 away from both 0 (same sign) and 2 (opposite): 2 and 4 pair."""
    positions = [(2, 3), (3, 0), (0, 3), (3, 0), (1, 3), (1, 1)]
    found = classify_vortices(positions, [1, -1, -1, 1, 1, -1])
    assert found.dipoles.tolist() == [[1, 3], [2, 4], [0, 5]]
    assert found.clusters == ()


def test_a_dipole_found_in_the_second_round():
    """Round 1 takes {0, 1}; then 2 and 3, each nearer 1 before, pair up."""
    positions = [
        (0, 0),
        (1, 0),
        (2.5, 0),
        (-2, 0),
        (20, 0),
        (21, 0),
        (20, 10),
        (21, 10),
    ]
    charges = [1, -1, 1, -1, 1, 1, -1, -1]
    assert_as_reference(np.array(positions), np.array(charges))
    got = classify_vortices(positions, charges)
    np.testing.assert_array_equal(got.dipoles, [[0, 1], [2, 3]])
    assert [c.tolist() for c in got.clusters] == [[4, 5], [6, 7]]
