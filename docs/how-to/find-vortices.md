# How to find the vortices of a field

`detect_vortices(simu, A, smoothing, floor=0.1)` returns the vortices of a
field of `NLSE`, `GPE`, `CNLSE` or `DDGPE`: the places where the phase winds
round four neighbouring points and the beam is bright.
[Callbacks](../callbacks.md#track_vortices----record-the-vortices) has the
rule in full.

## In one field

A Gaussian beam carrying two opposite vortices, 200 µm apart:

```python
import numpy as np

from NLSE import NLSE, classify_vortices, detect_vortices, track_vortices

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

vortices = detect_vortices(simu, E_in, smoothing=50e-6)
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
`floor=0` keeps the windings of the noise outside the beam too. The keyword
`capacity` only sizes the first launch's list: more vortices cost a second
launch, not a wrong answer.

## During a run

`track_vortices` is the callback that does the same every `save_every` steps.
Its arguments are `save_every`, the list it appends to, `smoothing` and,
optionally, `floor`:

```python
found = []
simu.out_field(E_in, L, callback=track_vortices, callback_args=(50, found, 50e-6))
z, positions, charges, planes = found[-1]
groups = classify_vortices(positions, charges)
print(f"{len(charges)} vortices at y = {positions[0, 1] * 1e6:+.0f} um")
print(f"{len(groups.dipoles)} dipole, {len(groups.clusters)} clusters")
```

```text
2 vortices at y = -1 um
1 dipole, 0 clusters
```

Each entry of `found` is `(z, positions, charges, planes)`. The detection runs
on the solver's backend, and only the list of vortices comes back to the host.
By the last detection ($z = 9$ mm) the pair has moved 4 µm along $-y$: two
opposite vortices travel together, across the line that joins them. `classify_vortices` sorts one
plane's vortices into dipoles and clusters of the same sign
([Reeves et al.](https://arxiv.org/abs/1209.5824)), as indices into the
positions: here the pair is one dipole. A vortex in neither is a cluster of
one.

## Batches and coupled fields

`planes` gives each vortex's plane, a flat index into the field's
`shape[:-2]`: the members of a batch, and the two components of `CNLSE` and
`DDGPE`. `classify_vortices` takes one plane at a time:

```python
first = planes == 0
groups = classify_vortices(positions[first], charges[first])
```

A 1D or 3D solver raises `ValueError`.
