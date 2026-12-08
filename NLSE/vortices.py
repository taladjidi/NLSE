"""Vortices of a field's planes: found where the field is, then classified.

``detect_vortices`` runs the backend's ``plaquette_vortices`` kernel
(kernels/vortices.py): the phase's winding round each plaquette of each plane,
kept where the field is bright about it, and brings back only the list, with
each plaquette's four corners, from which the host places each vortex at the
zero of the bilinear interpolant. ``classify_vortices`` sorts one plane's
vortices into dipoles and same-sign clusters (Reeves et al., arXiv:1209.5824).
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
from numpy.typing import ArrayLike
from scipy.sparse import coo_array
from scipy.sparse.csgraph import connected_components
from scipy.spatial import KDTree

from .kernels import moments, vortices

if TYPE_CHECKING:
    from .solvers.nlse import NLSE

# Grid axes of the solvers detect_vortices takes: NLSE, GPE, CNLSE and DDGPE.
PLANE_AXES = 2
# Where a plaquette whose interpolant has no usable zero puts its vortex: its
# centre, in cells from its first corner.
CENTRE = 0.5
# How far past a k-d tree's distance the exact one may lie, relative: the
# tree and np.hypot round differently by a few ulps. Only widens the set of
# candidates the exact distances are taken over.
TREE_SLACK = 1e-9
# The mask box's least half-side, in cells: a box of 2 x 2 points.
LEAST_HALF_BOX = 1
# Vortices a k-d tree query is asked for: the source itself, when it is in
# the tree, and its nearest.
NEIGHBOURS = 2
# Indices in a dipole or a link.
PAIR = 2
# A charge's two signs, in the order rule 2 takes them.
SIGNS = (1, -1)


class Vortices(NamedTuple):
    """Vortices of a stack of planes, sorted by plane, then row, then column.

    Attributes:
        positions (np.ndarray): ``(n, 2)`` float64, (x, y) in m: the zero of the
            field's bilinear interpolant on its plaquette.
        charges (np.ndarray): ``(n,)`` int32 windings: +1 for ``(x - x0) + i (y -
            y0)``, whose phase turns counter-clockwise in (x, y).
        planes (np.ndarray): ``(n,)`` int64, each one's plane as a flat index of
            the field's ``shape[:-2]``, batch and component axes included
            (``np.unravel_index(planes, A.shape[:-2])``); 0 for a single plane.
    """

    positions: np.ndarray
    charges: np.ndarray
    planes: np.ndarray


class VortexClusters(NamedTuple):
    """One plane's vortices sorted by the two rules of Reeves et al.

    Attributes:
        dipoles (np.ndarray): ``(m, 2)`` int64 index pairs ``i < j``, in the
            order rule 1 found them.
        clusters (tuple): The vortices in no dipole, as int64 index arrays, one
            per cluster, a free vortex a cluster of one; each sorted, and
            ordered by their first index.
    """

    dipoles: np.ndarray
    clusters: tuple


def _box_half_widths(simu: NLSE, smoothing: float) -> tuple[int, int]:
    """Return the mask box's half-rows and half-columns for a length.

    Args:
        simu (NLSE): The solver, for its grid.
        smoothing (float): Half the box's side in m.

    Returns:
        tuple: ``smoothing`` in cells of y and of x, rounded, from 1 to half
            the grid's points along that axis.
    """
    rows, cols = (
        min(max(round(smoothing / float(step)), LEAST_HALF_BOX), points // 2)
        for step, points in ((simu.delta_Y, simu.NY), (simu.delta_X, simu.NX))
    )
    return rows, cols


def _bilinear_zeros(corners: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return where each plaquette's bilinear interpolant is 0, in cells.

    With the corners z0 at (0, 0), z1 at (1, 0), z2 at (1, 1) and z3 at (0, 1)
    in (u, v) = (column, row), the interpolant is ``z0 + B u + C v + D u v``.
    It is 0 where ``P = z0 + B u`` and ``Q = C + D u`` are parallel, a
    quadratic in u, and then at ``v = -Re(P Q*) / |Q|^2``. Of the two roots, the
    one nearest the plaquette, clipped to it; with neither, its centre.

    Args:
        corners (np.ndarray): ``(n, 4)`` complex, each plaquette's z0 ... z3.

    Returns:
        tuple: u and v, ``(n,)`` float64 each, in [0, 1].
    """
    z0, z1, z2, z3 = np.asarray(corners, dtype=np.complex128).T
    B, C, D = z1 - z0, z3 - z0, z2 - z1 - z3 + z0
    a = (B * D.conj()).imag
    b = (z0 * D.conj()).imag + (B * C.conj()).imag
    c = (z0 * C.conj()).imag
    best_u, best_v = np.full(len(a), CENTRE), np.full(len(a), CENTRE)
    best = np.full(len(a), np.inf)
    with np.errstate(divide="ignore", invalid="ignore"):
        # The stable pair of roots: q / a and c / q; a = 0 leaves -c / b.
        q = -(b + np.copysign(np.sqrt(b * b - 4 * a * c), b)) / 2
        for u in (q / a, c / q):
            P, Q = z0 + B * u, C + D * u
            v = -(P * Q.conj()).real / (Q * Q.conj()).real
            outside = np.hypot(u - np.clip(u, 0, 1), v - np.clip(v, 0, 1))
            better = np.isfinite(u) & np.isfinite(v) & (outside < best)
            best = np.where(better, outside, best)
            best_u = np.where(better, np.clip(u, 0, 1), best_u)
            best_v = np.where(better, np.clip(v, 0, 1), best_v)
    return best_u, best_v


def _vortex_list(kernels, A, threshold, half_rows: int, half_cols: int, capacity: int):
    """Return the kernel's list and corners, launched again if it overflowed.

    Args:
        kernels: The backend's kernel module.
        A: The field on the backend.
        threshold (np.ndarray): Each plane's least box sum.
        half_rows (int): Half the mask box's rows.
        half_cols (int): Half the mask box's columns.
        capacity (int): Rows of the first launch's list.

    Returns:
        tuple: The ``(n, COLUMNS)`` int32 list and the ``(n, CORNERS)`` corners.
    """
    count, found, corners = kernels.plaquette_vortices(
        A, threshold, half_rows, half_cols, capacity
    )
    if count <= capacity:
        return found, corners
    return kernels.plaquette_vortices(A, threshold, half_rows, half_cols, count)[1:]


def detect_vortices(
    simu: NLSE,
    A: Any,
    smoothing: float,
    floor: float = 0.1,
    *,
    capacity: int = vortices.CAPACITY,
) -> Vortices:
    """Return the vortices of each plane of a field, found on its backend.

    A plaquette of four neighbouring points holds a vortex where the field's
    phase winds round it (periodic at the grid's edges). One is kept where
    ``|A|^2``, averaged over a square box about it of side ``2 smoothing``,
    is at least ``floor`` times its plane's mean: in the noise outside a
    beam, phase singularities are everywhere and none is a vortex of the
    beam. Only the vortices' list and their plaquettes' corners leave the
    device.

    Args:
        simu (NLSE): An NLSE, GPE, CNLSE or DDGPE solver.
        A (Any): Its field, ``(*batch, NY, NX)`` or ``(*batch, 2, NY, NX)``, on
            the solver's backend or as a numpy array.
        smoothing (float): Half the mask box's side in m: a few healing lengths.
        floor (float): The box's least mean intensity, over the plane's mean;
            0 keeps every winding.
        capacity (int): Rows of the device list of a first launch; more
            vortices run it once again with room for all.

    Returns:
        Vortices: Positions, charges and planes, sorted by plane, then
            plaquette.

    Raises:
        ValueError: If the solver's grid is not a plane, or the field's last
            axes are not its grid.
    """
    if len(simu._last_axes) != PLANE_AXES:
        raise ValueError(
            f"detect_vortices takes the planes of NLSE, GPE, CNLSE or DDGPE, not "
            f"{type(simu).__name__}'s {len(simu._last_axes)}D grid"
        )
    if tuple(A.shape[-PLANE_AXES:]) != (simu.NY, simu.NX):
        raise ValueError(
            f"a field of shape {tuple(A.shape)} is not on the {simu.NY} x {simu.NX} grid"
        )
    if isinstance(A, np.ndarray):
        A = simu._backend.from_numpy(A)
    kernels = simu._backend.kernels
    half_rows, half_cols = _box_half_widths(simu, smoothing)
    planes = math.prod(A.shape[:-PLANE_AXES])
    # The box's least sum: floor x the plane's mean |A|^2 x the box's points.
    mean = kernels.intensity_moments(A, planes)[:, moments.SUM] / (simu.NY * simu.NX)
    threshold = floor * mean * (2 * half_rows) * (2 * half_cols)
    found, corners = _vortex_list(kernels, A, threshold, half_rows, half_cols, capacity)
    order = np.lexsort((found[:, vortices.PLAQUETTE], found[:, vortices.PLANE]))
    found, corners = found[order], corners[order]
    rows, cols = np.divmod(found[:, vortices.PLAQUETTE].astype(np.int64), simu.NX)
    u, v = _bilinear_zeros(corners)
    # From the window in float64, as periodic_axis spaces the axes; the last
    # plaquettes' far halves wrap to the first.
    width, height = (float(extent) for extent in simu.window)
    x = -width / 2 + np.mod(cols + u, simu.NX) * (width / simu.NX)
    y = -height / 2 + np.mod(rows + v, simu.NY) * (height / simu.NY)
    return Vortices(
        np.stack((x, y), axis=-1),
        found[:, vortices.CHARGE].copy(),
        found[:, vortices.PLANE].astype(np.int64),
    )


def _distances(positions: np.ndarray, i: np.ndarray, j: np.ndarray) -> np.ndarray:
    """Return the distances of pairs (i, j): the one formula every rule compares."""
    return np.hypot(
        positions[i, 0] - positions[j, 0], positions[i, 1] - positions[j, 1]
    )


def _within(p, tree: KDTree, sources, targets, reach):
    """Return the pairs (source, another target) within each source's reach.

    Args:
        p (np.ndarray): ``(n, 2)`` positions.
        tree (KDTree): The tree of ``p[targets]``.
        sources (np.ndarray): Indices searched from.
        targets (np.ndarray): The tree's indices.
        reach (np.ndarray): Each source's radius; TREE_SLACK is added.

    Returns:
        tuple: The pairs' i (a source) and j (a target), ``i != j``.
    """
    balls = tree.query_ball_point(p[sources], reach * (1 + TREE_SLACK))
    i = np.repeat(sources, [len(ball) for ball in balls])
    members = np.fromiter((m for ball in balls for m in ball), np.int64, len(i))
    j = targets[members]
    return i[i != j], j[i != j]


def _nearest(p: np.ndarray, sources: np.ndarray, targets: np.ndarray):
    """Return each source's distance to its nearest other target, and the pairs.

    Args:
        p (np.ndarray): ``(n, 2)`` positions.
        sources (np.ndarray): Indices searched from.
        targets (np.ndarray): Indices searched; they may hold the sources.

    Returns:
        tuple: ``(n,)`` distances, inf off the sources and where there is no
            other target; and the candidate pairs' i, j and distance.
    """
    nearest = np.full(len(p), np.inf)
    if len(sources) == 0 or len(targets) == 0:
        empty = np.empty(0, dtype=np.int64)
        return nearest, (empty, empty, np.empty(0))
    tree = KDTree(p[targets])
    # The farthest of the neighbours found: past the source itself where it is
    # a target (a missing neighbour comes back at inf).
    near = tree.query(p[sources], k=NEIGHBOURS)[0]
    reach = np.where(np.isfinite(near), near, 0).max(axis=1)
    i, j = _within(p, tree, sources, targets, reach)
    d = _distances(p, i, j)
    np.minimum.at(nearest, i, d)
    return nearest, (i, j, d)


def _mutual_opposite_pairs(positions: np.ndarray, signs: np.ndarray) -> np.ndarray:
    """Return rule 1's pairs: opposite signs, each at the other's nearest distance.

    A vortex's nearest neighbours are all those at its least distance, so a
    tie does not hide an opposite-sign partner behind a same-sign one. Where
    a vortex has several such partners, the pairs are taken in (i, j) order,
    each vortex once: the lowest indices win.

    Args:
        positions (np.ndarray): ``(n, 2)`` positions.
        signs (np.ndarray): ``(n,)`` signs of the charges.

    Returns:
        np.ndarray: ``(m, 2)`` int64 local index pairs ``i < j``.
    """
    everyone = np.arange(len(signs))
    nearest, (i, j, d) = _nearest(positions, everyone, everyone)
    tied = (i < j) & (d == nearest[i]) & (d == nearest[j]) & (signs[i] * signs[j] < 0)
    i, j = i[tied], j[tied]
    order = np.lexsort((j, i))
    used = np.zeros(len(signs), dtype=bool)
    pairs = []
    for a, b in zip(i[order].tolist(), j[order].tolist(), strict=True):
        if not (used[a] or used[b]):
            used[a] = used[b] = True
            pairs.append((a, b))
    return np.array(pairs, dtype=np.int64).reshape(-1, PAIR)


def _dipoles(positions: np.ndarray, signs: np.ndarray):
    """Return rule 1's dipoles, repeated until it finds none, and those left.

    Args:
        positions (np.ndarray): ``(n, 2)`` positions.
        signs (np.ndarray): ``(n,)`` signs of the charges.

    Returns:
        tuple: ``(m, 2)`` int64 index pairs in the order found, and the
            indices in no dipole.
    """
    alive = np.arange(len(signs))
    dipoles = [np.empty((0, PAIR), dtype=np.int64)]
    pairs = _mutual_opposite_pairs(positions, signs)
    while len(pairs):
        dipoles.append(alive[pairs])
        alive = np.delete(alive, pairs.ravel())
        pairs = _mutual_opposite_pairs(positions[alive], signs[alive])
    return np.concatenate(dipoles), alive


def _same_sign_links(p: np.ndarray, signs: np.ndarray) -> np.ndarray:
    """Return rule 2's links: same-sign pairs closer than either's opposite.

    Args:
        p (np.ndarray): ``(n, 2)`` positions of the vortices in no dipole.
        signs (np.ndarray): ``(n,)`` signs of their charges.

    Returns:
        np.ndarray: ``(m, 2)`` int64 index pairs ``i < j``.
    """
    links = [np.empty((0, PAIR), dtype=np.int64)]
    for sign in SIGNS:
        own, other = np.flatnonzero(signs == sign), np.flatnonzero(signs == -sign)
        if len(own) == 0:
            continue
        if len(other) == 0:
            # None of the other sign is left: one cluster holds them all.
            links.append(np.stack((own[:-1], own[1:]), axis=1))
            continue
        opposite = _nearest(p, own, other)[0]
        i, j = _within(p, KDTree(p[own]), own, own, opposite[own])
        linked = (i < j) & (_distances(p, i, j) < np.minimum(opposite[i], opposite[j]))
        links.append(np.stack((i[linked], j[linked]), axis=1))
    return np.concatenate(links)


def _clusters(links: np.ndarray, alive: np.ndarray) -> tuple:
    """Return the connected sets of links, as sorted arrays of ``alive``'s indices.

    Args:
        links (np.ndarray): ``(m, 2)`` pairs, as positions in ``alive``.
        alive (np.ndarray): The vortices in no dipole, sorted.

    Returns:
        tuple: One int64 array per cluster, ordered by their first index.
    """
    if len(alive) == 0:
        return ()
    graph = coo_array(
        (np.ones(len(links)), (links[:, 0], links[:, 1])),
        shape=(len(alive), len(alive)),
    )
    count, label = connected_components(graph, directed=False)
    return tuple(sorted((alive[label == c] for c in range(count)), key=lambda m: m[0]))


def classify_vortices(positions: ArrayLike, charges: ArrayLike) -> VortexClusters:
    """Sort one plane's vortices into dipoles and clusters (arXiv:1209.5824).

    Rule 1, repeated until it finds none: two opposite-sign vortices each the
    other's nearest form a dipole and leave. Rule 2, on those left: two
    same-sign vortices closer to each other than either is to an
    opposite-sign one are linked, and a cluster is a connected set of links.
    Distances are Euclidean (no periodic images), all from one formula; a
    vortex's nearest neighbours are all those at its least distance; where it
    has several opposite-sign ones, the lowest indices pair first; a
    same-sign pair as far apart as one of them is from an opposite-sign vortex
    is not linked.

    Args:
        positions (np.ndarray): ``(n, 2)`` positions, as ``Vortices.positions``
            of one plane.
        charges (np.ndarray): ``(n,)`` charges; only their signs count.

    Returns:
        VortexClusters: The dipoles and the clusters, as indices into the
            inputs.
    """
    positions = np.asarray(positions, dtype=np.float64).reshape(-1, PLANE_AXES)
    signs = np.sign(np.asarray(charges))
    dipoles, alive = _dipoles(positions, signs)
    links = _same_sign_links(positions[alive], signs[alive])
    return VortexClusters(dipoles, _clusters(links, alive))
