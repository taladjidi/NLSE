# How to find the vortices of a field

NLSE does not detect vortices: [PhaseUtils](https://taladjidi.github.io/PhaseUtils/) does, with
`PhaseUtils.vortices.detect_vortices(field, smoothing, floor=0.1, *, spacing,
origin, periodic)`. It takes a NumPy array of the field and returns the places
where the phase winds round four neighbouring points and the beam is bright.
`spacing` and `origin` are the grid's step and its first point in m, and
`periodic=True` closes the grid on itself, as NLSE's FFTs do. Install it with
`pip install "PhaseUtils @ git+https://github.com/taladjidi/PhaseUtils"`; its
documentation has the rule in full.

## In one field

A Gaussian beam carrying two opposite vortices, 200 µm apart:

```python
import numpy as np

from NLSE import NLSE
from PhaseUtils.vortices import classify_vortices, detect_vortices

L = 1e-2
simu = NLSE(
    alpha=0, power=1.05, window=2e-3, n2=-1.6e-11, V=None, L=L, NX=256, NY=256
)


def vortex(x, y, charge, core=20e-6):
    """Return a vortex at the origin of (x, y): a tanh core and a winding."""
    return np.tanh(np.hypot(x, y) / core) * np.exp(1j * charge * np.arctan2(y, x))


beam = np.exp(-(simu.XX**2 + simu.YY**2) / 0.5e-3**2)
pair = vortex(simu.XX - 100e-6, simu.YY - 3e-6, +1) * vortex(
    simu.XX + 100e-6, simu.YY - 3e-6, -1
)
E_in = (beam * pair).astype(np.complex64)

width, height = (float(e) for e in simu.window)
vortices = detect_vortices(
    E_in,
    smoothing=50e-6,
    spacing=(width / simu.NX, height / simu.NY),
    origin=(-width / 2, -height / 2),
    periodic=True,
)
for (x, y), charge in zip(vortices.positions, vortices.charges):
    print(f"x = {x * 1e6:+.0f} um, y = {y * 1e6:+.0f} um, charge {charge:+d}")
```

```text
x = -100 um, y = +3 um, charge -1
x = +100 um, y = +3 um, charge +1
```

`positions` is in m, sorted by plane, then by the row and column of the
plaquette, and a charge of +1 turns the phase counter-clockwise in (x, y).
For `smoothing` take a few healing lengths (the cores here are 20 µm wide);
`floor=0` keeps the windings of the noise outside the beam too.

A vortex is kept where `|A|^2`, averaged over a square box of half side
`smoothing` about it, is at least `floor` times the plane's mean intensity.

## During a run

A callback does the same every `save_every` steps. Write it once, with
PhaseUtils' `detect_vortices` inside; its arguments are `save_every`, the list
it appends to, `smoothing` and, optionally, `floor`:

```python
def track_vortices(simu, A, z, i, save_every, found, smoothing, floor=0.1):
    """Save the vortices of the field every save_every steps (a callback)."""
    if i % save_every == 0:
        width, height = (float(e) for e in simu.window)
        field = simu.to_numpy(A)
        found.append(
            (
                z,
                *detect_vortices(
                    field,
                    smoothing,
                    floor,
                    spacing=(width / simu.NX, height / simu.NY),
                    origin=(-width / 2, -height / 2),
                    periodic=True,
                ),
            )
        )


found = []
simu.out_field(E_in, L, callback=track_vortices, callback_args=(20, found, 50e-6))
z, positions, charges, planes = found[-1]
groups = classify_vortices(positions, charges)
print(f"{len(charges)} vortices at y = {positions[0, 1] * 1e6:+.0f} um")
print(f"{len(groups.dipoles)} dipole, {len(groups.offsets) - 1} clusters")
```

```text
2 vortices at y = -1 um
1 dipole, 0 clusters
```

Each entry of `found` is `(z, positions, charges, planes)`. The field comes
back to the host with `simu.to_numpy`, and PhaseUtils detects there.
By the last detection ($z = 9$ mm) the pair has moved 4 µm along $-y$: two
opposite vortices travel together, across the line that joins them.
`classify_vortices` sorts one plane's vortices into dipoles and clusters of the
same sign ([Reeves et al.](https://arxiv.org/abs/1209.5824)), as indices into
the positions: here the pair is one dipole. A vortex in neither is a cluster of
one. The clusters are flat: cluster `c` is
`groups.members[groups.offsets[c]:groups.offsets[c + 1]]`.

## Batches and coupled fields

`planes` gives each vortex's plane, a flat index into the field's
`shape[:-2]`: the members of a batch, and the two components of `CNLSE` and
`DDGPE`. `classify_vortices` takes one plane at a time:

```python
first = planes == 0
groups = classify_vortices(positions[first], charges[first])
```

[PhaseUtils' documentation](https://taladjidi.github.io/PhaseUtils/) lists the rest of its API.
