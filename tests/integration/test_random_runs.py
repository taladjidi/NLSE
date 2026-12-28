"""Random runs, each done two ways that must give the same field.

Every case draws the shapes, dtype, layout, splitting and medium of a run from
its seed, so that they meet in combinations no other test writes down.

The grids are too small for the steps tuned to a machine (the CPU's blocked and
mixed-domain steps, the GPUs' passes over both axes), which have their own tests in
``tests/backends/``.
"""

import copy
from dataclasses import dataclass, field, replace

import numpy as np
import pytest
from helpers import SMALL, as_numpy, assign_as_built
from NLSE import (
    CNLSE,
    DDGPE,
    GPE,
    NLSE,
    CNLSE_1d,
    Method,
    NLSE_1d,
    NLSE_3d,
    NLSE_radial,
    Splitting,
)
from scipy.constants import c, epsilon_0

WAVENUMBER = 2 * np.pi / 780e-9  # 1/m, the solvers' default wavelength
FIELD = 1e3  # V/m, the peak of an optical field
INTENSITY = c * epsilon_0 / 2 * FIELD**2  # W/m^2, FIELD's
LENGTH = 1e-2  # m, over which N2 turns the peak by PHASE
PHASE = 0.6  # rad
N2 = PHASE / (WAVENUMBER * INTENSITY * LENGTH)  # m^2/W


@dataclass(frozen=True)
class Setting:
    """What a solver's random cases are drawn around, in its own units."""

    grid: tuple
    fixed: dict  # constructor arguments no case changes
    scales: dict  # the medium, each given a random factor
    potential: float
    nl_length: float
    delta_z: float  # under the split-step limit of every case (settle_as_given)
    peak: float = FIELD
    pair: dict = field(default_factory=dict)  # attributes of the second component
    reservoir: dict = field(default_factory=dict)


_OPTICS = {"power": 1.0, "window": 2e-3, "L": LENGTH}
_MEDIUM = {"n2": N2, "alpha": 40.0, "Isat": 2 * INTENSITY}
_COUPLED = {**_MEDIUM, "n12": -0.4 * N2, "omega": 120.0}
_PAIR = {"alpha2": 25.0, "n22": 0.5 * N2, "I_sat2": INTENSITY}
_PLANE = {"NX": SMALL, "NY": SMALL}
_BEAM = {"potential": 1e-5, "nl_length": 1e-4, "delta_z": 1e-4}
SETTINGS = {
    NLSE: Setting((SMALL, SMALL), {**_OPTICS, **_PLANE}, _MEDIUM, **_BEAM),
    NLSE_1d: Setting((SMALL,), {**_OPTICS, "NX": SMALL}, _MEDIUM, **_BEAM),
    NLSE_radial: Setting((SMALL,), {**_OPTICS, "NX": SMALL}, _MEDIUM, **_BEAM),
    NLSE_3d: Setting(
        (16, 12, 20),
        {
            "energy": 1e-6,
            "window": (2e-3, 2e-3, 1e-12),
            "D0": 8e-26,
            "vg": 2e8,
            "L": LENGTH,
            "NX": 12,
            "NY": 16,
            "NZ": 20,
        },
        _MEDIUM,
        **_BEAM,
    ),
    CNLSE: Setting(
        (SMALL, SMALL), {**_OPTICS, **_PLANE}, _COUPLED, pair=_PAIR, **_BEAM
    ),
    CNLSE_1d: Setting(
        (SMALL,), {**_OPTICS, "NX": SMALL}, _COUPLED, pair=_PAIR, **_BEAM
    ),
    GPE: Setting(
        (SMALL, SMALL),
        {"N": 1e5, "window": 100e-6, "m": 1.44e-25, **_PLANE},
        {"g": 1.2e-10, "gamma": 60.0, "sat": 2e12},
        potential=120.0,
        nl_length=5e-6,
        delta_z=1e-4,
        peak=1e6,
    ),
    DDGPE: Setting(
        (SMALL, SMALL),
        {
            "power": 1.0,
            "window": 16.0,
            "T": 1.0,
            "omega_exc": 2.0,
            "omega_cav": 2.2,
            "k_z": 3.0,
            **_PLANE,
        },
        {"g": 0.5, "gamma": 0.2, "omega": 1.0, "detuning": 0.4},
        potential=0.4,
        nl_length=1.0,
        delta_z=0.03,
        peak=1.0,
        reservoir={"g12": 0.2, "gamma_in": 0.2, "gamma_r": 0.3, "g_r": 0.2},
    ),
}
# Arguments that take a map over the grid besides one value a member.
MAPPED = ("n2", "alpha", "Isat", "g", "gamma", "sat")
# Those a run may leave out, and the value that does: infinite, or zero.
SATURATIONS = ("Isat", "sat")
OPTIONAL = ("alpha", "gamma", "omega", *SATURATIONS)
# What a callback may change (docs/how-to/write-a-callback.md). An operator assigned
# to simu.propagator has its test in tests/backends/test_one_axis_passes.py.
CALLBACK_SETS = ("nl_length", "omega", "V")
# How often a value is drawn one a member (in a batch), as a map, or left out; how
# often a batch axis is written out, and a potential, width or drive is the rarer.
PER_MEMBER, MAP, LEFT_OUT = 0.4, 0.2, 0.4
WRITTEN_OUT, COMPLEX_V, DOUBLE, DRIVEN, RESERVOIR = 0.7, 0.25, 0.25, 0.6, 0.3
SPREAD = (0.5, 1.5)  # a value, over its scale
MAP_SPREAD = (0.7, 1.3)  # a map's, over the grid
ABSORPTION = 0.2  # Im V over its scale
BEAM_WIDTH2 = 0.25  # the beam's 1/e field radius squared, over the half window's
NOISE = 0.1  # over the beam
STEPS = (8, 20)  # a run's, the last excluded
RK4_CUT = 4  # an RK4 run's steps are as much shorter, under its own limit
DRIVE = 0.5  # DDGPE's, 1/ps in the units of its field
DRIVE_WIDTH = 4.0  # um
COMPONENTS = 2  # fields of a coupled run
REDRAWN = 0.5  # another value, over the case's
STRIDE = 2  # elements from one value of a strided array to the next
BATCHES = ((), (), (2,), (3,), (2, 3))
WIDTHS = (np.complex64, np.complex128)
SEEDS = range(2)
# Relative L2 error of the worst member, by the field's dtype: 3.5 times the worst
# of 1296 cases a backend at complex64 (4.1e-6, Yoshida), 14 times at complex128.
TOLERANCES = {np.complex64: 1.5e-5, np.complex128: 1e-12}
STEP_ROUNDOFF = 1e-12  # relative, of the step a run settles
SETTLE = NLSE._settle_delta_z


@dataclass(frozen=True)
class Case:
    """One random run: what the solver is built with, its field and its steps."""

    cls: type
    arguments: dict
    pair: dict
    field: np.ndarray
    batch: tuple
    splitting: Splitting
    method: Method
    steps: int
    driven: bool

    @property
    def setting(self) -> Setting:
        """Return what the case was drawn around."""
        return SETTINGS[self.cls]

    @property
    def dtype(self) -> type:
        """Return the field's dtype."""
        return self.field.dtype.type


def smaller_shapes(grid):
    """Return the shapes of the maps that broadcast to a grid of more values."""
    return [(*grid[:-1], 1)] if len(grid) == 1 else [grid[-1:], (*grid[:-1], 1)]


def draw_map(rng, scale, shapes):
    """Return a map around a scale, of one of these shapes."""
    return scale * rng.uniform(*MAP_SPREAD, shapes[rng.integers(len(shapes))])


def draw_value(rng, cls, name, batch):
    """Return a scalar, one value a member of the batch, or a map over the grid."""
    setting = SETTINGS[cls]
    grid, scale = setting.grid, setting.scales[name]
    member_axes = len(grid) + issubclass(cls, CNLSE)
    kind = rng.random()
    if batch and kind < PER_MEMBER:
        shape = tuple(b if rng.random() < WRITTEN_OUT else 1 for b in batch)
        return scale * rng.uniform(*SPREAD, shape + (1,) * member_axes)
    elif name in MAPPED and kind > 1 - MAP:
        return draw_map(rng, scale, (grid, grid[-1:], (*grid[:-1], 1)))
    elif name in OPTIONAL and kind > 1 - LEFT_OUT:
        return np.inf if name in SATURATIONS else 0.0
    else:
        return float(scale * rng.uniform(*SPREAD))


def draw_potential(rng, scale, grid, coupled, batch):
    """Return None, or a real or complex potential broadcastable to the field."""
    shapes = [None, grid, grid, (1, *grid), grid[-1:], (*grid[:-1], 1)]
    if batch:
        shapes += [(*batch, *(1,) * coupled, *grid)] * 2
    shape = shapes[rng.integers(len(shapes))]
    if shape is None:
        return None
    V = scale * rng.uniform(-1, 1, shape)
    if rng.random() < COMPLEX_V:
        return V + 1j * ABSORPTION * scale * rng.uniform(-1, 1, shape)
    else:
        return V


def draw_field(rng, setting, coupled, batch, dtype):
    """Return a Gaussian beam with noise, the batch and the pair's axes first."""
    axes = [np.linspace(-1, 1, n, endpoint=False) for n in setting.grid]
    r2 = sum(x**2 for x in np.meshgrid(*axes, indexing="ij"))
    shape = (*batch, *(COMPONENTS,) * coupled, *setting.grid)
    noise = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    beam = setting.peak * np.exp(-r2 / BEAM_WIDTH2)
    return (beam * (1 + NOISE * noise)).astype(dtype)


def draw_case(rng, cls, batches=BATCHES, widths=WIDTHS) -> Case:
    """Return a random run of a solver, its field of one of these widths."""
    setting, coupled = SETTINGS[cls], issubclass(cls, CNLSE)
    batch = batches[rng.integers(len(batches))]
    arguments = {name: draw_value(rng, cls, name, batch) for name in setting.scales}
    arguments |= {
        k: v for k, v in setting.reservoir.items() if rng.random() < RESERVOIR
    }
    arguments["nl_length"] = float(rng.integers(2)) * setting.nl_length
    arguments["V"] = draw_potential(
        rng, setting.potential, setting.grid, coupled, batch
    )
    schemes = [*Splitting] if cls is DDGPE else [*Splitting, Method.RK4]
    scheme = schemes[rng.integers(len(schemes))]
    rk4 = scheme is Method.RK4
    dtype = widths[-1] if rng.random() < DOUBLE else widths[0]
    return Case(
        cls,
        arguments,
        {name: v * rng.uniform(*SPREAD) for name, v in setting.pair.items()},
        draw_field(rng, setting, coupled, batch, dtype),
        batch,
        Splitting.LIE if rk4 else scheme,
        scheme if rk4 else Method.SPLIT_STEP,
        steps=int(rng.integers(*STEPS)),
        driven=cls is DDGPE and rng.random() < DRIVEN,
    )


def build(case, backend, **changes):
    """Return the case's solver, some constructor arguments changed."""
    arguments = {**case.setting.fixed, **case.arguments, **changes}
    simu = case.cls(**arguments, backend=backend)
    for name, value in case.pair.items():
        setattr(simu, name, value)
    return simu


def run(case, simu, E=None, steps=None, callback=None):
    """Return the field after the case's steps, or a part of them, on the host."""
    E = case.field if E is None else E
    steps = steps or case.steps
    delta_z = case.setting.delta_z / (RK4_CUT if case.method is Method.RK4 else 1)
    options = {
        "splitting": case.splitting,
        "method": case.method,
        "callback": callback,
        "verbose": False,
    }
    if case.cls is DDGPE:
        r2 = (simu.XX**2 + simu.YY**2) / DRIVE_WIDTH**2
        beam = (DRIVE * case.driven * np.exp(-r2)).astype(np.complex64)
        # One sample a step is read, and twice as many are given.
        drive = (beam, np.ones(2 * case.steps, dtype=np.complex64)) * 2
        options["callback_args"] = [drive] if callback is None else [drive, ()]
        del options["method"]  # DDGPE's out_field takes none
        out = simu.out_field(E, steps * delta_z, None, delta_z, **options)
    else:
        out = simu.out_field(E, steps * delta_z, delta_z, normalize=False, **options)
    return np.array(as_numpy(simu, out))


def attribute(cls, argument):
    """Return the attribute a constructor argument is kept under."""
    return cls._argument_attributes.get(argument, argument)


def redraw(rng, case, names):
    """Return one of these arguments at random, and another value for it."""
    names = [n for n in names if case.arguments.get(n) is not None]
    name = names[rng.integers(len(names))]
    value = case.arguments[name]
    known = {**case.setting.scales, "nl_length": case.setting.nl_length}
    if np.ndim(value) == 0 and value in (0, np.inf):
        return name, known[name]
    else:
        return name, REDRAWN * value


def one_member(case, value, index):
    """Return what one member of the batch takes of an argument."""
    tail = len(case.setting.grid) + issubclass(case.cls, CNLSE)
    if np.ndim(value) <= tail:
        return value
    lead = value.shape[:-tail]
    index = index[len(index) - len(lead) :]
    mine = value[tuple(i if n > 1 else 0 for i, n in zip(index, lead, strict=True))]
    if mine.size == 1:
        return mine.item()
    else:
        return mine.reshape(mine.shape[-len(case.setting.grid) :])


def each_member_alone(case, rng, backend):
    """A batch gives the fields its members give one at a time."""
    alone = [
        run(
            case,
            build(
                case,
                backend,
                **{k: one_member(case, v, index) for k, v in case.arguments.items()},
            ),
            case.field[index],
        )
        for index in np.ndindex(*case.batch)
    ]
    return run(case, build(case, backend)), np.reshape(alone, case.field.shape)


def assigned_after_a_run(case, rng, backend):
    """A parameter assigned after a run counts as if given to the constructor."""
    name, other = redraw(rng, case, case.arguments)
    simu, built = build(case, backend, **{name: other}), build(case, backend)
    run(case, simu)
    if isinstance(simu, DDGPE):
        simu.reservoir = None  # the run's, which the next would start from
    assign_as_built(simu, attribute(case.cls, name), case.arguments[name], built)
    for twin, value in case.pair.items():
        setattr(simu, twin, value)
    return run(case, simu), run(case, built)


def assigned_by_a_callback(case, rng, backend):
    """A parameter a callback assigns counts from the next step on."""
    name, other = redraw(rng, case, CALLBACK_SETS)
    at = int(rng.integers(1, case.steps - 2))
    first, second = build(case, backend), build(case, backend)
    assign = Assign(at, attribute(case.cls, name), other)
    whole = run(case, build(case, backend), callback=assign)
    middle = run(case, first, steps=at + 1)
    setattr(second, attribute(case.cls, name), other)
    if isinstance(second, DDGPE):
        second.reservoir = first.reservoir
    return whole, run(case, second, middle, steps=case.steps - at - 1)


class Assign:
    """A callback assigning an attribute once, after a given step."""

    def __init__(self, at, name, value) -> None:
        self.at, self.name, self.value = at, name, value

    def __call__(self, simu, A, z, i):
        if i == self.at:
            if self.name == "V":
                simu.set_medium(self.value)
            else:
                setattr(simu, self.name, self.value)


def copied_after_a_run(case, rng, backend):
    """A copy of a solver that ran gives the field a new solver gives."""
    simu = build(case, backend)
    run(case, simu)
    if isinstance(simu, DDGPE):
        simu.reservoir = None
    return run(case, copy.deepcopy(simu)), run(case, build(case, backend))


def cut_in_two(case, rng, backend):
    """Two runs, one from the other's field, give the field of one."""
    simu, at = build(case, backend), int(rng.integers(1, case.steps - 1))
    middle = run(case, simu, steps=at)
    cut = run(case, simu, middle, steps=case.steps - at)
    return cut, run(case, build(case, backend))


def maps_written_out(case, rng, backend):
    """A map of fewer values than the grid gives the field of its broadcast one."""
    grid, scales = case.setting.grid, case.setting.scales
    names = [name for name in scales if name in MAPPED]
    name = names[rng.integers(len(names))]
    small = draw_map(rng, scales[name], smaller_shapes(grid))
    given = {**case.arguments, name: small}
    full = {
        key: np.broadcast_to(v, (*np.shape(v)[: -len(grid)], *grid)).copy()
        for key, v in given.items()
        if key in (*MAPPED, "V") and v is not None
    }
    assert np.size(small) < full[name].size
    return run(case, build(case, backend, **full)), run(
        case, build(case, backend, **{name: small})
    )


def laid_out(array, layout, simu, dtype):
    """Return an array of the same values in another layout, of the run's width."""
    width = dtype if np.iscomplexobj(array) else dtype().real.dtype
    array = np.asarray(array, width)
    match layout:
        case "fortran":
            return np.asfortranarray(array)
        case "strided":
            wide = np.zeros((*array.shape[:-1], STRIDE * array.shape[-1]), width)
            wide[..., ::STRIDE] = array
            return wide[..., ::STRIDE]
        case _:
            return simu._backend.from_numpy(np.ascontiguousarray(array.T)).T


def run_laid_out(case, layout, backend):
    """Return the field of the case's run, its field and its maps in a layout."""
    simu = build(case, backend)
    for name in (*MAPPED, "V"):
        value = case.arguments.get(name)
        if np.ndim(value) > 1:
            array = laid_out(value, layout, simu, case.dtype)
            setattr(simu, attribute(case.cls, name), array)
    return run(case, simu, laid_out(case.field, layout, simu, case.dtype))


def other_layout(case, rng, backend):
    """An array that is not C-contiguous is read by its values, on the host or not."""
    layouts = ["strided"]
    if case.field.ndim > 1:  # an axis alone has one order
        layouts.append("fortran")
        if case.dtype is np.complex64:  # MLX and CL run complex128 on the CPU
            layouts.append("transposed on the backend")
    got = [run_laid_out(case, layout, backend) for layout in layouts]
    return np.stack(got), np.stack([run(case, build(case, backend))] * len(got))


def other_scheme(case, rng):
    """Return the case under another scheme of its solver."""
    schemes = [(s, Method.SPLIT_STEP) for s in Splitting]
    if case.cls is not DDGPE:
        schemes.append((Splitting.LIE, Method.RK4))
    schemes.remove((case.splitting, case.method))
    splitting, method = schemes[rng.integers(len(schemes))]
    return replace(case, splitting=splitting, method=method)


def after_another_run(case, rng, backend):
    """A run leaves nothing to the next: another scheme, and width, came before it."""
    simu = build(case, backend)
    # A complex128 run moves the solver off a backend without double precision:
    # there, the run before is of this one's width.
    width = case.dtype
    if simu._backend.supports_double_precision():
        width = np.complex64 if width is np.complex128 else np.complex128
    run(other_scheme(case, rng), simu, case.field.astype(width))
    if isinstance(simu, DDGPE):
        simu.reservoir = None
    return run(case, simu), run(case, build(case, backend))


def cpu_in_double(case, rng, backend):
    """Every backend gives the field the CPU gives in complex128."""
    want = run(case, build(case, "CPU"), case.field.astype(np.complex128))
    return run(case, build(case, backend)), want


WAYS = (
    each_member_alone,
    assigned_after_a_run,
    assigned_by_a_callback,
    copied_after_a_run,
    cut_in_two,
    maps_written_out,
    other_layout,
    after_another_run,
    cpu_in_double,
)


def worst_member(case, got, want):
    """Return the largest relative L2 distance of a member's component."""
    points = np.prod(case.setting.grid)
    distance = np.linalg.norm((got - want).reshape(-1, points), axis=-1)
    return float(np.max(distance / np.linalg.norm(want.reshape(-1, points), axis=-1)))


def settle_as_given(simu, A, z, delta_z, *args, **options):
    """Settle a run's step, which no limit may lower: the two ways would differ."""
    settled = SETTLE(simu, A, z, delta_z, *args, **options)
    assert settled == pytest.approx(delta_z, rel=STEP_ROUNDOFF), (
        "a case past its step limit"
    )
    return settled


def summary(case):
    """Return what a failure needs of its case: its scheme and its shapes."""
    shapes = {name: np.shape(v) or v for name, v in case.arguments.items()}
    scheme = f"{case.splitting.name} {case.method.name}"
    return f"{case.dtype.__name__} {scheme}, {case.steps} steps, {case.batch}: {shapes}"


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("way", WAYS, ids=lambda way: way.__name__)
@pytest.mark.parametrize("cls", SETTINGS, ids=lambda cls: cls.__name__)
# The advice on splittings, and complex128 moving a run off CL and MLX.
@pytest.mark.filterwarnings("ignore:splitting=:UserWarning")
@pytest.mark.filterwarnings("ignore:The .* backend does not support double:UserWarning")
def test_a_random_run_is_the_same_both_ways(
    monkeypatch, backend, cls, way, seed
) -> None:
    """Catches a layout, dtype or medium that goes wrong only beside another."""
    monkeypatch.setattr(NLSE, "_settle_delta_z", settle_as_given)
    rng = np.random.default_rng((seed, [*SETTINGS].index(cls), WAYS.index(way)))
    batches = [batch for batch in BATCHES if batch or way is not each_member_alone]
    # In double precision the CPU would be compared with itself.
    widths = WIDTHS[:1] if way is cpu_in_double else WIDTHS
    case = draw_case(rng, cls, batches, widths)
    got, want = way(case, rng, backend)
    assert worst_member(case, got, want) <= TOLERANCES[case.dtype], summary(case)
