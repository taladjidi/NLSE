"""Expansion of the kernel templates the CUDA and OpenCL backends share.

Both GPU backends keep their kernels as C source with ``{{...}}``
placeholders, and compile several variants of each: one per float width, and
one per kind of potential. The two source files are different dialects but the
variant machinery is the same, so it lives here rather than twice over.

Nothing here imports cupy or pyopencl, and nothing here touches a device: a
template is text until a backend compiles it. That is deliberate — it means
the CUDA variants can be generated and checked on a machine with no CUDA,
which is otherwise the half of this code that no local test can reach.

It also holds the small array formulas several backends share, such as
``rabi_slope``: plain operators, on whichever arrays they are given.
"""

import enum
import re
import struct
from pathlib import Path

import numpy as np

from . import moments, pair_peak

CALLBACK_SOURCE = Path(__file__).parent / "cuda_source" / "fft_callbacks.cu"
KERNEL_SOURCE = Path(__file__).parent / "cuda_source" / "kernels.cu"
NONLINEAR_SOURCE = Path(__file__).parent / "cuda_source" / "nonlinear_step.cuh"
MOMENTS_SOURCE = Path(__file__).parent / "shared_source" / "intensity_moments.h"
PAIR_PEAK_SOURCE = Path(__file__).parent / "shared_source" / "pair_peak.h"
CHI_SOURCE = Path(__file__).parent / "shared_source" / "chi_medium.h"
RADIAL_SOURCE = Path(__file__).parent / "shared_source" / "radial_product.h"
FUSED_AXIS_SOURCE = Path(__file__).parent / "shared_source" / "fused_axis.h"
LOSS_SOURCE = Path(__file__).parent / "shared_source" / "loss_series.h"

# How fft_callbacks.cu opens a callback. cuFFT calls a __device__ function,
# so this is what expand_v_blocks renames in each callback twin.
CALLBACK_DECL = "__device__ void"

# Suffixes of the twins that take a potential. The twin that takes none keeps
# the bare name.
REAL_V_SUFFIX = "_v"
COMPLEX_V_SUFFIX = "_cv"

VBLOCK = re.compile(r"// \{\{VBLOCK\}\}\n(.*?)\n// \{\{END_VBLOCK\}\}", re.DOTALL)

# Prefix of the twin an INCREMENT_BLOCK kernel gains, which adds an increment
# buffer to the field it reads: complex64's split step (cl_source/kernels.cl).
INCREMENT_PREFIX = "increment_"
INCREMENT_BLOCK = re.compile(
    r"// \{\{INCREMENT_BLOCK\}\}\n(.*?)\n// \{\{END_INCREMENT_BLOCK\}\}", re.DOTALL
)
# The lines such a kernel marks, each alone on its line: where it takes the
# buffer, and where it adds the buffer's element at an index to a value.
INCREMENT_ARG = re.compile(r"^([ \t]*)INCREMENT_ARG\n", re.MULTILINE)
INCREMENT_ADD = re.compile(
    r"^([ \t]*)INCREMENT_ADD\((\w+), ([^)\n]+)\)\n", re.MULTILINE
)

# Prefix of the twin a GRID_BLOCK kernel gains, which reads the medium terms its
# marker names as grids rather than numbers (cl_source/kernels.cl,
# cuda_source/kernels.cu).
GRID_PREFIX = "grid_"
GRID_BLOCK = re.compile(
    r"// \{\{GRID_BLOCK\}\}([\w ]+)\n(.*?)\n// \{\{END_GRID_BLOCK\}\}", re.DOTALL
)
# A comment alone on its line, not a marker, which a grid twin drops: the plain
# twin's may say a term is uniform.
COMMENT_LINE = re.compile(r"^[ \t]*//(?! \{\{).*\n", re.MULTILINE)
# How a grid twin takes a term and reads it, by dialect, as replacements for
# the term's name (the first group). OpenCL offsets its launches, so a term is
# a buffer and its start, read as V is (_v_variants); CUDA launches each member
# at its own pointers (batching.per_member), so a term is read at the thread.
GRID_FORMS = {
    "OpenCL": (
        r"__global const {{FP_TYPE}}* \1, const int \1_start",
        r"\1[\1_start + GRID_ID]",
    ),
    "CUDA": (r"const {{FP_TYPE}}* \1", r"\1[idx]"),
}

PLACEHOLDER = re.compile(r"\{\{(\w+)\}\}")

# Numpy type of each scalar type a kernel parameter declares, by width: the
# OpenCL C specification, "Built-in Scalar Data Types" (float 32-bit, double
# 64-bit, int a 32-bit two's complement integer).
SCALAR_ARG_DTYPES = {"float": np.float32, "double": np.float64, "int": np.int32}

# A V_ARG definition, as _v_variants emits it ahead of each twin; its body is
# empty in the twin that takes no potential.
V_ARG_DEFINE = r"^#define V_ARG\(v\)(.*)$"
V_ARG_USE = re.compile(r"V_ARG\(\w+\)")

# The vocabulary a template may draw on. A backend substitutes every one of
# these that its dialect uses, so a placeholder outside this set is one nobody
# will fill in: it reaches the device compiler verbatim, where it is a syntax
# error with no indication of where it came from.
PLACEHOLDERS = frozenset(
    {
        "FP_TYPE",  # the real type: float or double
        "FP2_TYPE",  # its two-component form, used for complex values
        "FACTOR2_TYPE",  # OpenCL increment_grid factors: double2 where the device can
        "FP_SUFFIX",  # what a literal of that type is suffixed with
        "SINCOS_FUNC",  # the combined sine/cosine, which CUDA names per width
        "NONLINEAR_FIELDS",  # NlseNonlinear's scalars, from NONLINEAR_FIELDS
        "INFO_WORDS",  # the bound on its size, from INFO_WORDS
        "VBLOCK",  # markers, consumed by expand_v_blocks rather than
        "END_VBLOCK",  # substituted
        "INCREMENT_BLOCK",  # markers, consumed by expand_increment_blocks
        "END_INCREMENT_BLOCK",
        "GRID_BLOCK",  # markers, consumed by expand_grid_blocks
        "END_GRID_BLOCK",
    }
)

# Rabi coupling a backend passes when a run has none, in rad/m: the coupled
# kernels then add a zero slope and rotate by a zero angle.
NO_RABI_COUPLING = 0.0
# cos(x) - 1 = -2 sin(x / 2)^2: the half-angle identity's 2, dimensionless.
HALF_ANGLE_FACTOR = 2.0


def rabi_rotation_terms(angle):
    """Return cos(angle) - 1 and sin(angle), the Rabi kernels' rotation, in float64.

    The cosine less 1 comes from the half angle, so it keeps its own precision
    where the cosine itself would be rounded near 1 (rabi_rotate in the kernels).

    Args:
        angle (float or np.ndarray): The rotation, omega * dz, in rad.

    Returns:
        tuple[float, float]: cos(angle) - 1 and sin(angle).
    """
    angle = np.asarray(angle, dtype=np.float64)
    half_sin = np.sin(angle / HALF_ANGLE_FACTOR)
    return -HALF_ANGLE_FACTOR * half_sin * half_sin, np.sin(angle)


def rabi_slope(k1, k2, A1, A2, omega):
    """Add the Rabi coupling to the two components' RK4 slopes.

    ``k1 - 1j * omega * A2`` and ``k2 - 1j * omega * A1``: the slope of the
    rotation ``rabi_coupling`` applies over a step. A batched omega
    broadcasts against the components.

    Args:
        k1 (array): Slope of the first component
        k2 (array): Slope of the second component
        A1 (array): First component the slopes were evaluated at
        A2 (array): Second component the slopes were evaluated at
        omega (float or np.ndarray): Rabi coupling strength

    Returns:
        tuple[array, array]: The two slopes with the coupling added.
    """
    rate = -1j * omega
    return k1 + rate * A2, k2 + rate * A1


class RabiPlacement(enum.IntEnum):
    """Where coupled_nl_prop_c rotates the Rabi coupling (kernels.cu)."""

    NONE = 0  # no coupling
    BEFORE = 1  # rotate, then the nonlinear step: opens a Strang step
    AFTER = 2  # the nonlinear step, then rotate: closes a Lie or Strang step


class Rk4StageMode(enum.IntEnum):
    """What a whole-stage RK4 kernel does with the slope accumulator."""

    SET = 0  # stage 1: acc = rhs, out = A + c*rhs
    ADD = 1  # stages 2-3: acc += w*rhs, out = A + c*rhs
    SPEND = 2  # stage 4: out = A + c*(acc + rhs), acc untouched


# Prefix -> the modes a kernel takes as an int, rendered as #defines ahead of
# the source so the device code names a mode as the Python caller does.
SOURCE_MODES: dict[str, type[enum.IntEnum]] = {
    "RABI": RabiPlacement,
    "RK4": Rk4StageMode,
}

_V_UNDEF = "#undef V_ARG\n#undef V_PHASE\n#undef V_LOSS\n"
_V_PASS_UNDEF = "#undef V_PASS\n"


def _v_variants(address_space: str, *, v_start: bool = False) -> tuple:
    """Return the three spellings of a potential, as (suffix, macros, undefs).

    Absent, real and complex, in that order.

    ``V_ARG`` is the whole parameter, comma included, so it can vanish
    entirely. ``V_PHASE`` and ``V_LOSS`` are additive *terms* rather than
    values, for the same reason: with no potential they leave nothing behind
    rather than an added zero, so each twin is the instruction stream it would
    have been written by hand. ``V_LOSS`` is empty for a real V too — only a
    complex potential has a gain/loss part. ``V_PASS`` hands the potential on
    to ``nlse_nonlinear_element``, cast to the twin's type, comma included. It
    is a pointer, which only CUDA passes: with ``v_start`` it is left
    undefined, so a source that used it would not compile.

    Args:
        address_space (str):
            Qualifier a pointer parameter needs in this dialect, with its trailing
            space: ``"__global "`` for OpenCL, empty for CUDA.
        v_start (bool): Whether each potential comes with ``<name>_start``, the
            index of its first element in its buffer, which every read adds.
            OpenCL passes a buffer, never a pointer into one, so a member's
            block of a batched V is its buffer and its start.

    Returns:
        tuple: Three ``(suffix, macro_definitions, undefinitions)`` triples.
    """
    start = " const int v##_start," if v_start else ""
    at = "(i) + v##_start" if v_start else "i"
    passes = (
        ("", "", "")
        if v_start
        else (
            "#define V_PASS(v)\n",
            f"#define V_PASS(v) ({address_space}const {{{{FP_TYPE}}}}*)(v),\n",
            f"#define V_PASS(v) ({address_space}const {{{{FP2_TYPE}}}}*)(v),\n",
        )
    )
    undef = _V_UNDEF if v_start else _V_UNDEF + _V_PASS_UNDEF
    return (
        (
            "",
            "#define V_ARG(v)\n#define V_PHASE(v, i)\n#define V_LOSS(v, i)\n"
            + passes[0],
            undef,
        ),
        (
            REAL_V_SUFFIX,
            f"#define V_ARG(v) {address_space}const {{{{FP_TYPE}}}}* v,{start}\n"
            f"#define V_PHASE(v, i) + (v)[{at}]\n"
            "#define V_LOSS(v, i)\n" + passes[1],
            undef,
        ),
        (
            COMPLEX_V_SUFFIX,
            f"#define V_ARG(v) {address_space}const {{{{FP2_TYPE}}}}* v,{start}\n"
            f"#define V_PHASE(v, i) + (v)[{at}].x\n"
            f"#define V_LOSS(v, i) + (v)[{at}].y\n" + passes[2],
            undef,
        ),
    )


def expand_v_blocks(
    source: str, decl: str, address_space: str = "", *, v_start: bool = False
) -> str:
    """Emit a no-V, a real-V and a complex-V twin of each VBLOCK kernel.

    V is a bare pointer, so the three cases cannot share one entry point:
    whether V is there at all changes the signature, and a real and a complex V
    differ in width. Each is compiled separately, so no run pays for a case it
    is not in — no wider load, no extra register, no branch.

    They are generated rather than written out because the three bodies are
    otherwise the same arithmetic three times over, and the copies drift: what
    a potential does to a step is stated once, in one kernel, and the variants
    follow from it.

    Args:
        source (str): Kernel source containing VBLOCK-marked kernels.
        decl (str): How this dialect opens a kernel, e.g. ``"__kernel void"``;
            a function's return type may follow it.
        address_space (str):
            Qualifier a pointer parameter needs, with its trailing space.
        v_start (bool): Whether a potential comes with its start, as for
            ``_v_variants``.

    Returns:
        str: Source with each marked block replaced by its three twins.
    """
    variants = _v_variants(address_space, v_start=v_start)
    named = re.compile(r"(" + re.escape(decl) + r" (?:[\w{}]+ )?)(\w+)\(")

    def expand(match: re.Match) -> str:
        block = match.group(1)
        return "".join(
            macros + named.sub(r"\1\2" + suffix + "(", block, count=1) + "\n" + undef
            for suffix, macros, undef in variants
        )

    return VBLOCK.sub(expand, source)


def expand_increment_blocks(source: str, decl: str, address_space: str = "") -> str:
    """Emit a plain and an increment twin of each INCREMENT_BLOCK kernel.

    The plain twin drops the marked lines, so it is the kernel as written
    without them. The increment twin, named ``INCREMENT_PREFIX`` + its name,
    takes ``increment`` where INCREMENT_ARG stands and adds ``increment[i]``
    to the value INCREMENT_ADD names, with OpenCL C's vector ``+=`` (CUDA's
    float2 has none). One body, so the two steps cannot drift apart. Run it
    before ``expand_v_blocks``: each twin keeps the VBLOCK its block holds.

    Args:
        source (str): Kernel source containing INCREMENT_BLOCK-marked kernels.
        decl (str): How this dialect opens a kernel, e.g. ``"__kernel void"``.
        address_space (str):
            Qualifier a pointer parameter needs, with its trailing space.

    Returns:
        str: Source with each marked block replaced by its two twins.
    """
    named = re.compile(r"(" + re.escape(decl) + r" )(\w+)\(")
    argument = rf"\1{address_space}const {{{{FP2_TYPE}}}}* increment,\n"
    return INCREMENT_BLOCK.sub(
        lambda match: _increment_twins(match.group(1), named, argument), source
    )


def expand_grid_blocks(source: str, decl: str, dialect: str) -> str:
    """Emit a plain and a grid twin of each GRID_BLOCK kernel.

    The plain twin is the block as written, byte for byte. The grid twin,
    named ``GRID_PREFIX`` + its name, takes each term the marker names as a
    grid and reads it at the work item, as ``GRID_FORMS`` spells it in the
    dialect. Run it first: each twin keeps the blocks its block holds.

    Args:
        source (str): Kernel source containing GRID_BLOCK-marked kernels.
        decl (str): How this dialect opens a kernel, e.g. ``"__kernel void"``.
        dialect (str): ``"OpenCL"`` or ``"CUDA"``, a key of ``GRID_FORMS``.

    Returns:
        str: Source with each marked block replaced by its two twins.
    """
    named = re.compile(r"(" + re.escape(decl) + r" )(\w+)\(")
    forms = GRID_FORMS[dialect]
    return GRID_BLOCK.sub(
        lambda match: _grid_twins(match.group(2), match.group(1).split(), named, forms),
        source,
    )


def _grid_twins(block: str, terms: list, named: re.Pattern, forms: tuple) -> str:
    """Return a marked block's plain twin, then its grid twin.

    Args:
        block (str): The text between the GRID_BLOCK markers.
        terms (list of str): The parameters the grid twin reads as grids.
        named (re.Pattern): Matches the kernel's opening, its name the second group.
        forms (tuple of str): The dialect's ``GRID_FORMS``: how a term is taken
            and how it is read.

    Returns:
        str: The two twins, one after the other.
    """
    taken, read = forms
    header, body = COMMENT_LINE.sub("", block).split("{\n", 1)
    words = "|".join(terms)
    header = re.sub(rf"const \{{\{{FP_TYPE\}}\}} ({words})\b", taken, header)
    body = re.sub(rf"\b({words})\b", read, body)
    grid = named.sub(r"\1" + GRID_PREFIX + r"\2(", header, count=1) + "{\n" + body
    return block + "\n" + grid


def _increment_twins(block: str, named: re.Pattern, argument: str) -> str:
    """Return a marked block's plain twin, then its increment twin.

    Args:
        block (str): The text between the INCREMENT_BLOCK markers.
        named (re.Pattern): Matches the kernel's opening, its name the second group.
        argument (str): What INCREMENT_ARG becomes in the increment twin, as a
            replacement for its match.

    Returns:
        str: The two twins, one after the other.
    """
    plain = INCREMENT_ADD.sub("", INCREMENT_ARG.sub("", block))
    added = INCREMENT_ADD.sub(
        r"\1\2 += increment[\3];\n", INCREMENT_ARG.sub(argument, block)
    )
    return plain + "\n" + named.sub(r"\1" + INCREMENT_PREFIX + r"\2(", added, count=1)


def kernel_names(source: str, decl: str) -> list:
    """Return every kernel name a source declares, in order.

    A backend builds its host-side kernel dictionary from this rather than
    listing the names by hand, so a kernel cannot exist on one side and not the
    other, and the generated twins need no second list to keep in step.

    Args:
        source (str): Kernel source, already expanded.
        decl (str): How this dialect opens a kernel, e.g. ``"__kernel void"``.

    Returns:
        list: The declared kernel names.
    """
    return re.findall(re.escape(decl) + r" (\w+)\(", source)


def kernel_arg_dtypes(source: str, decl: str) -> dict:
    """Return the argument types of every kernel a source declares, by name.

    pyopencl passes a scalar argument cheaply only when told its type, and the
    types are read from the source rather than from the compiled program: the
    driver reports them only for a program built from source, and pyopencl
    loads a cached binary on most platforms.

    Args:
        source (str):
            Kernel source, already expanded and with its float types filled in.
        decl (str): How this dialect opens a kernel, e.g. ``"__kernel void"``.

    Returns:
        dict: Kernel name -> one entry per argument, in order: None for a pointer,
            the numpy scalar type otherwise.
    """
    pattern = re.compile(
        V_ARG_DEFINE + "|" + re.escape(decl) + r" (\w+)\(([^{]*)\)\s*\{",
        re.MULTILINE,
    )
    v_arg = ""
    dtypes = {}
    for match in pattern.finditer(source):
        if match.group(2) is None:
            v_arg = match.group(1).strip()
        else:
            dtypes[match.group(2)] = _parameter_dtypes(match.group(3), v_arg)
    return dtypes


def _parameter_dtypes(parameters: str, v_arg: str) -> list:
    """Return the argument types of one parameter list, V_ARG expanded.

    Args:
        parameters (str): The text between a kernel's parentheses.
        v_arg (str): What V_ARG expands to here: its parameters, or nothing.

    Returns:
        list: None for a pointer, the numpy scalar type otherwise.
    """
    dtypes = []
    for parameter in V_ARG_USE.sub(lambda _: v_arg, parameters).split(","):
        words = parameter.split()
        if not words:
            continue
        if "*" in parameter:
            dtypes.append(None)
        elif len(words) >= 2 and words[-2] in SCALAR_ARG_DTYPES:
            dtypes.append(SCALAR_ARG_DTYPES[words[-2]])
        else:
            raise ValueError(
                f"kernel parameter {parameter.strip()!r} has a type "
                f"SCALAR_ARG_DTYPES does not map"
            )
    return dtypes


# What the two propagator store callbacks in cuda_source/fft_callbacks.cu are
# called, by whether the propagator is shared across a batch of fields.
STORE_CALLBACKS = {
    False: "nlse_store_propagator",
    True: "nlse_store_propagator_batched",
}

# What each placeholder becomes, by dialect and field width. CUDA spells the
# complex element as a vector type: cufft(Double)Complex are the same types,
# under names nvrtc cannot reach without cuFFT headers. OpenCL C overloads
# sincos for both widths, so its templates have no SINCOS_FUNC.
FLOAT_TYPES = {
    "CUDA": {
        "complex64": {
            "FP_TYPE": "float",
            "FP2_TYPE": "float2",
            "FP_SUFFIX": "f",
            "SINCOS_FUNC": "sincosf",
        },
        "complex128": {
            "FP_TYPE": "double",
            "FP2_TYPE": "double2",
            "FP_SUFFIX": "",
            "SINCOS_FUNC": "sincos",
        },
    },
    "OpenCL": {
        "complex64": {"FP_TYPE": "float", "FP2_TYPE": "float2", "FP_SUFFIX": "f"},
        "complex128": {"FP_TYPE": "double", "FP2_TYPE": "double2", "FP_SUFFIX": ""},
    },
    # MLX has no complex128, and Metal no double.
    "Metal": {
        "complex64": {"FP_TYPE": "float", "FP2_TYPE": "float2", "FP_SUFFIX": "f"},
    },
}

# The words intensity_moments.h and pair_peak.h are written in, by dialect: memory spaces as a
# pointer names them (GLOBAL, LOCAL, PRIVATE) and as a group array is declared
# (SHARED), a group barrier, and the kernel and ids of a launch of groups by
# members. Metal has no KERNEL: MLX writes the signature (mlx_kernels).
# LID is the type of a local id: OpenCL keeps get_local_id's own, because
# PoCL 6.0 can lose a cast of it across a barrier (docs/optimization-log.md).
MOMENTS_DIALECTS = {
    "OpenCL": {
        "KERNEL": "__kernel void",
        "GLOBAL": "__global",
        "LOCAL": "__local",
        "PRIVATE": "__private",
        "SHARED": "__local",
        "DEVICE": "",
        "SYNC()": "barrier(CLK_LOCAL_MEM_FENCE)",
        "LID": "size_t",
        "LOCAL_ID": "get_local_id(0)",
        "LOCAL_SIZE": "((int)get_local_size(0))",
        "GROUP_ID": "((int)get_group_id(0))",
        "GROUPS": "((int)get_num_groups(0))",
        "MEMBER": "((int)get_group_id(1))",
    },
    "CUDA": {
        "KERNEL": 'extern "C" __global__ void',
        "GLOBAL": "",
        "LOCAL": "",
        "PRIVATE": "",
        "SHARED": "__shared__",
        "DEVICE": "__device__",
        "SYNC()": "__syncthreads()",
        "LID": "int",
        "LOCAL_ID": "((int)threadIdx.x)",
        "LOCAL_SIZE": "((int)blockDim.x)",
        "GROUP_ID": "((int)blockIdx.x)",
        "GROUPS": "((int)gridDim.x)",
        "MEMBER": "((int)blockIdx.y)",
    },
    "Metal": {
        "GLOBAL": "device",
        "LOCAL": "threadgroup",
        "PRIVATE": "thread",
        "DEVICE": "",
        "LID": "int",
        "SYNC()": "threadgroup_barrier(mem_flags::mem_threadgroup)",
    },
}


def moments_source(dtype, dialect: str) -> str:
    """Return intensity_moments.h, ready to compile, at a field's width.

    The dialect's words, then the columns and the largest group from
    ``moments``, the one place they are defined, as ``#define`` lines.

    Args:
        dtype (npt.DTypeLike): Complex type of the field.
        dialect (str): ``"OpenCL"``, ``"CUDA"`` or ``"Metal"``.

    Returns:
        str: The source.

    Raises:
        ValueError: If the dialect or the width has no source.
    """
    if dialect not in MOMENTS_DIALECTS:
        raise ValueError(f"no intensity_moments for {dialect!r}")
    else:
        words = {
            **MOMENTS_DIALECTS[dialect],
            **{f"MOMENT_{name}": index for name, index in moments.COLUMNS.items()},
            "MOMENTS": moments.MOMENTS,
            "MOMENT_GROUP": moments.GROUP,
        }
        defines = "".join(f"#define {word} {value}\n" for word, value in words.items())
        return fill_types(defines + MOMENTS_SOURCE.read_text(), dtype, dialect)


def pair_peak_source(dtype, dialect: str) -> str:
    """Return pair_peak.h, ready to compile, at a field's width.

    The dialect's words (``MOMENTS_DIALECTS``), the terms of a point and the
    largest group (``moments.GROUP``), as ``#define`` lines.

    Args:
        dtype (npt.DTypeLike): Complex type of the field.
        dialect (str): ``"OpenCL"``, ``"CUDA"`` or ``"Metal"``.

    Returns:
        str: The source.

    Raises:
        ValueError: If the dialect or the width has no source.
    """
    if dialect not in MOMENTS_DIALECTS:
        raise ValueError(f"no pair_peak for {dialect!r}")
    else:
        words = {
            **MOMENTS_DIALECTS[dialect],
            "PAIR_TERMS": pair_peak.TERMS,
            "PAIR_GROUP": moments.GROUP,
        }
        defines = "".join(f"#define {word} {value}\n" for word, value in words.items())
        return fill_types(defines + PAIR_PEAK_SOURCE.read_text(), dtype, dialect)


# chi_medium.h's words beyond MOMENTS_DIALECTS': a 64-bit INDEX (CUDA's long is
# 32 bits on Windows); PEAK_BITS, a float's bits as uint, ordered as floats >= 0
# with NaN above inf (fast math drops x != x); with a KERNEL, its id and an atomic
# max on those bits, which CUDA's PEAK_RAISE takes only above the peak it reads.
CHI_DIALECTS = {
    "OpenCL": {
        "INDEX": "long",
        "PEAK_BITS(v)": "as_uint(v)",
        "GLOBAL_ID": "((long)get_global_id(0))",
        "PEAK_MAX(p, v)": "atomic_max((volatile __global uint *)(p), PEAK_BITS(v))",
        "PEAK_RAISE(p, v)": (
            "((void)(PEAK_BITS(v) > *(volatile __global const uint *)(p)"
            " && PEAK_MAX(p, v)))"
        ),
    },
    "CUDA": {
        "INDEX": "long long",
        "PEAK_BITS(v)": "__float_as_uint(v)",
        "GLOBAL_ID": "((long long)blockIdx.x * blockDim.x + threadIdx.x)",
        "PEAK_MAX(p, v)": "atomicMax((unsigned int *)(p), PEAK_BITS(v))",
        "PEAK_RAISE(p, v)": (
            "((void)(PEAK_BITS(v) > __ldcg((const unsigned int *)(p))"
            " && PEAK_MAX(p, v)))"
        ),
    },
    "Metal": {"INDEX": "long", "PEAK_BITS(v)": "as_type<uint>(v)"},
}

# A word chi_source defines, by its first group.
CHI_WORD = re.compile(r"^#define (\w+)", re.MULTILINE)
# How nonlinear_step.cuh opens its VBLOCK functions, ahead of their return type.
NONLINEAR_DECL = "__device__ inline"

# The words that compile chi_medium.h's group reduction and kernel.
CHI_KERNEL_WORDS = ("KERNEL", "CHI_GROUP")


def chi_source(dtype, dialect: str, *, kernel: bool = True) -> str:
    """Return chi_medium.h, ready to compile, at a field's width.

    The dialect's words, the largest group (``moments.GROUP``) and the
    width's smallest normal number, as ``#define`` lines.

    Args:
        dtype (npt.DTypeLike): Complex type of the field.
        dialect (str): ``"OpenCL"``, ``"CUDA"`` or ``"Metal"``.
        kernel (bool): Whether to define ``CHI_KERNEL_WORDS``; without them the
            source is the device functions alone, which CUDA's fused steps
            prepend to their own (fused_axis.h).

    Returns:
        str: The source.

    Raises:
        ValueError: If the dialect or the width has no source.
    """
    if dialect not in CHI_DIALECTS:
        raise ValueError(f"no chi_medium for {dialect!r}")
    else:
        real = np.dtype(dtype).type(0).real.dtype
        suffix = "f" if real == np.float32 else ""
        words = {
            **MOMENTS_DIALECTS[dialect],
            **CHI_DIALECTS[dialect],
            "CHI_GROUP": moments.GROUP,
            "CHI_SMALLEST": f"{float(np.finfo(real).tiny)!r}{suffix}",
        }
        if not kernel:
            words = {w: v for w, v in words.items() if w not in CHI_KERNEL_WORDS}
        defines = "".join(f"#define {word} {value}\n" for word, value in words.items())
        return fill_types(defines + CHI_SOURCE.read_text(), dtype, dialect)


# radial_product.h's group: RADIAL_GROUP items (a power of two, within every
# backend's group limit: 256 on Apple's OpenCL) over one output node, summing
# RADIAL_ROWS rows of the field at once, each row's sum in its own registers.
RADIAL_GROUP = 128
RADIAL_ROWS = 4
# MLX applies T with its matrix product (mlx_kernels._hankel_rows).
RADIAL_DIALECTS = ("OpenCL", "CUDA")
# radial_product's stages: T (s A) times the multiplier; T A / s; and that plus base.
RADIAL_FORWARD = 0
RADIAL_BACK = 1
RADIAL_BACK_ADD = 2


def radial_source(dtype, dialect: str) -> str:
    """Return radial_product.h, ready to compile, at a field's width.

    The dialect's words (``MOMENTS_DIALECTS``), the group and its rows and
    the stages, as ``#define`` lines.

    Args:
        dtype (npt.DTypeLike): Complex type of the field.
        dialect (str): ``"OpenCL"`` or ``"CUDA"``.

    Returns:
        str: The source.

    Raises:
        ValueError: If the dialect or the width has no source.
    """
    if dialect not in RADIAL_DIALECTS:
        raise ValueError(f"no radial_product for {dialect!r}")
    else:
        words = {
            **MOMENTS_DIALECTS[dialect],
            "RADIAL_GROUP": RADIAL_GROUP,
            "RADIAL_ROWS": RADIAL_ROWS,
            "RADIAL_FORWARD": RADIAL_FORWARD,
            "RADIAL_BACK": RADIAL_BACK,
            "RADIAL_BACK_ADD": RADIAL_BACK_ADD,
        }
        defines = "".join(f"#define {word} {value}\n" for word, value in words.items())
        return fill_types(defines + RADIAL_SOURCE.read_text(), dtype, dialect)


# fused_axis.h's words beyond CHI_DIALECTS'. UINDEX is INDEX unsigned;
# CONSTANT_AT a load of what no kernel writes; PASS a kernel's opening, of its
# group's threads and, on CUDA, MIN_GROUPS_: empty, or a comma and the groups an
# SM holds at once. OpenCL's last words are CUDA's own that nonlinear_step.cuh is
# written in.
FUSED_AXIS_DIALECTS = {
    "OpenCL": {
        "INLINE": "static inline __attribute__((always_inline))",
        "RESTRICT": "restrict",
        "UINDEX": "ulong",
        "LOCAL_ID": "((int)get_local_id(0))",
        "GROUP_ARRAY(name, size)": "__local float name[size]",
        "CONSTANT_AT(p, i)": "((p)[i])",
        "PEAK_FLOAT(bits)": "as_float(bits)",
        "PASS(threads)": (
            "__kernel __attribute__((reqd_work_group_size(threads, 1, 1))) void"
        ),
        "__device__": "static",
        "make_float2(a, b)": "((float2)((a), (b)))",
        "sincosf(x, s, c)": "(*(s) = sincos((x), (c)))",
        "fmaf": "fma",
        "sqrtf": "sqrt",
        "fmaxf": "fmax",
        "expf": "exp",
    },
    "CUDA": {
        "INLINE": "__device__ __forceinline__",
        "RESTRICT": "__restrict__",
        "UINDEX": "unsigned long long",
        "GROUP_ARRAY(name, size)": "extern __shared__ float name[]",
        "CONSTANT_AT(p, i)": "__ldg(&(p)[i])",
        "PEAK_FLOAT(bits)": "__uint_as_float(bits)",
        "PASS(threads)": (
            'extern "C" __global__ void __launch_bounds__(threads MIN_GROUPS_)'
        ),
    },
}


class FusedAxisMedium(enum.IntEnum):
    """The medium a line_pass is built for (fused_axis.h)."""

    KERR = 0  # alpha, g and Isat as arguments
    SWEEP = 1  # a row of them per member
    GRID = 2  # a map of each
    CHI = 3  # a chi(I) table per member, or one


class AxisPass(enum.IntEnum):
    """The kernel of one axis a build of fused_axis.h holds."""

    NONE = 0  # none: the others
    STEP = 1  # axis_pass
    INTENSITY = 2  # intensity_pass, a non-local step's first
    SMOOTH = 3  # smooth_pass, its second, on the other axis
    NONLOCAL = 4  # nonlocal_pass, its third
    RK4 = 5  # rk4_pass, a stage of an RK4 step


def fused_axis_source(dialect: str, defines: dict) -> str:
    """Return fused_axis.h, ready to compile for complex64.

    The dialect's words, the media, ``defines``, then the Kerr step's and the
    chi(I) step's device functions, ahead of the passes.

    Args:
        dialect (str): ``"OpenCL"`` or ``"CUDA"``.
        defines (dict): The shape of the pass, as ``PassShape.defines``
            gives it.

    Returns:
        str: The source.

    Raises:
        ValueError: If the dialect has no source.
    """
    if dialect not in FUSED_AXIS_DIALECTS:
        raise ValueError(f"no fused_axis for {dialect!r}")
    else:
        # chi_source defines the words it shares with intensity_moments.h
        words = {
            **FUSED_AXIS_DIALECTS[dialect],
            **{f"MEDIUM_{m.name}": int(m) for m in FusedAxisMedium},
            **{f"AXIS_{a.name}": int(a) for a in AxisPass},
            **defines,
        }
        chi = chi_source(np.complex64, dialect, kernel=False)
        shared = set(CHI_WORD.findall(chi))
        lines = "".join(
            f"#undef {word}\n" for word in words if word in shared
        ) + "".join(f"#define {word} {value}\n" for word, value in words.items())
        step = expand_v_blocks(
            # chi_source has defined DEVICE, so the loss goes in without loss_source
            LOSS_SOURCE.read_text()
            + NONLINEAR_SOURCE.read_text().replace("unsigned long long", "UINDEX"),
            NONLINEAR_DECL,
            f"{MOMENTS_DIALECTS[dialect]['GLOBAL']} ".lstrip(),
        )
        for placeholder, value in FLOAT_TYPES["CUDA"]["complex64"].items():
            step = step.replace("{{" + placeholder + "}}", value)
        return chi + lines + step + FUSED_AXIS_SOURCE.read_text()


# The base name of the nonlinear store callback in fft_callbacks.cu. Its twins
# carry the suffix ``v_suffix`` gives the potential.
NONLINEAR_CALLBACK = "nlse_store_nonlinear"

# The store callback that builds the propagator from one factor per axis.
SEPARABLE_CALLBACK = "nlse_store_propagator_separable"

# At complex64, where the inverse transform's output is an increment
# (NLSE._steps_by_increment): the store callback that adds it to the field
# and, by the base name of its twins, the one that takes the nonlinear step
# of the sum; and the forward transform's increment from three factors.
INCREMENT_CALLBACK = "nlse_store_increment"
INCREMENT_NONLINEAR_CALLBACK = "nlse_store_nonlinear_increment"
INCREMENT_SEPARABLE_CALLBACK = "nlse_store_increment_separable"

# NlseNonlinear's scalars after the potential's address, in order. The struct
# in fft_callbacks.cu is rendered from this and nonlinear_words packs from it,
# so the device and the host cannot read the block in different orders.
NONLINEAR_FIELDS = ("dz", "alpha", "g", "Isat")

# Bytes in one word of a store callback's block: a uint64, as _WRITE_INFO in
# backends/cupy_backend.py writes it.
WORD_BYTES = struct.calcsize("<Q")

# Words in that block. The largest it holds is NlseIncrementNonlinear at
# complex128: the potential's address, one double per field, a word each, then
# the field's address.
INFO_WORDS = 2 + len(NONLINEAR_FIELDS)

# What fft_callbacks.cu's layout placeholders become, at either width.
CALLBACK_LAYOUT = {
    "NONLINEAR_FIELDS": "\n    ".join(
        f"{{{{FP_TYPE}}}} {name};" for name in NONLINEAR_FIELDS
    ),
    "INFO_WORDS": str(INFO_WORDS),
}

# The one-thread kernel that rewrites a block, one parameter per word: words
# go by value, so that a CUDA graph records them with the launch.
WRITE_INFO_KERNEL = "nlse_write_info"
WRITE_INFO_SOURCE = (
    f'extern "C" __global__ void {WRITE_INFO_KERNEL}(unsigned long long* info, '
    + ", ".join(f"const unsigned long long w{i}" for i in range(INFO_WORDS))
    + ") {\n"
    + "".join(f"    info[{i}] = w{i};\n" for i in range(INFO_WORDS))
    + "}\n"
)


def fill_types(source: str, dtype, dialect: str) -> str:
    """Substitute the float types of a field's width into kernel source.

    Args:
        source (str): Kernel source with ``{{FP_TYPE}}``-style placeholders.
        dtype (npt.DTypeLike): Complex type of the field.
        dialect (str): The source's language, a key of ``FLOAT_TYPES``: ``"CUDA"``,
            ``"OpenCL"`` or ``"Metal"``.

    Returns:
        str: The source at that width.

    Raises:
        ValueError: If the dialect is unknown, or the field is of a width no source in
            that dialect is written for.

    """
    if dialect not in FLOAT_TYPES:
        raise ValueError(f"no float types for {dialect!r}: {sorted(FLOAT_TYPES)}")
    name = np.dtype(dtype).name
    if name not in FLOAT_TYPES[dialect]:
        raise ValueError(
            f"no {dialect} source for a {name} field: the {dialect} kernels take "
            f"{' and '.join(FLOAT_TYPES[dialect])}"
        )
    for placeholder, value in FLOAT_TYPES[dialect][name].items():
        source = source.replace("{{" + placeholder + "}}", value)
    return source


def mode_defines() -> str:
    """Return a ``#define`` per mode in ``SOURCE_MODES``.

    Returns:
        str: One line per mode, ``#define RABI_BEFORE 1`` and so on.

    """
    return "".join(
        f"#define {prefix}_{mode.name} {int(mode)}\n"
        for prefix, modes in SOURCE_MODES.items()
        for mode in modes
    )


def loss_source(dialect: str) -> str:
    """Return loss_series.h in a dialect, placeholders unfilled.

    Args:
        dialect (str): A key of ``MOMENTS_DIALECTS``.

    Returns:
        str: The DEVICE #define, then the header.

    """
    device = MOMENTS_DIALECTS[dialect]["DEVICE"]
    return f"#define DEVICE {device}\n" + LOSS_SOURCE.read_text()


def cuda_kernel_template() -> str:
    """Return the CUDA kernel template, with the step it shares prepended.

    Returns:
        str: The mode #defines, loss_series.h, nonlinear_step.cuh, then kernels.cu,
            placeholders unfilled.

    """
    step = loss_source("CUDA") + NONLINEAR_SOURCE.read_text()
    return mode_defines() + step + KERNEL_SOURCE.read_text()


def store_callbacks_source(dtype) -> str:
    """Return the cuFFT store callbacks, at a field's width.

    Compiled by cuFFT and not by any backend: the source goes to
    ``cupy.fft.config.set_cufft_callbacks``, which hands it to nvrtc and links
    the callback it is asked for into an FFT plan. Built here so it can be
    checked on a machine with no CUDA.

    Args:
        dtype (npt.DTypeLike):
            Complex type of the field, which fixes the callbacks' element type.

    Returns:
        str: The CUDA C defining every callback in ``STORE_CALLBACKS``,
            ``SEPARABLE_CALLBACK``, the three twins of ``NONLINEAR_CALLBACK``
            and of ``INCREMENT_NONLINEAR_CALLBACK``, ``INCREMENT_CALLBACK`` and
            ``INCREMENT_SEPARABLE_CALLBACK``.

    """
    step = loss_source("CUDA") + NONLINEAR_SOURCE.read_text()
    source = step + CALLBACK_SOURCE.read_text()
    for placeholder, value in CALLBACK_LAYOUT.items():
        source = source.replace("{{" + placeholder + "}}", value)
    return fill_types(expand_v_blocks(source, CALLBACK_DECL), dtype, "CUDA")


def nonlinear_words(pointer: int, dtype, **scalars) -> tuple:
    """Pack NlseNonlinear into the words of a store callback's block.

    Args:
        pointer (int): Device address of the potential, 0 for none.
        dtype (npt.DTypeLike):
            Complex type of the field, whose real width the scalars are stored at.
        **scalars (float):
            One value per name in ``NONLINEAR_FIELDS``. Read with ``float``, so a
            0-d device array is taken as the number it holds.

    Returns:
        tuple: The block's words as unsigned integers, the last zero-padded: three at
            complex64, five at complex128. NlseIncrementNonlinear's are these and
            the field's address.

    Raises:
        ValueError: If the scalars are not exactly the ones ``NONLINEAR_FIELDS`` names.

    """
    if set(scalars) != set(NONLINEAR_FIELDS):
        raise ValueError(
            f"NlseNonlinear holds {', '.join(NONLINEAR_FIELDS)}, not "
            f"{', '.join(sorted(scalars))}"
        )
    code = np.finfo(dtype).dtype.char
    # Little-endian, as every CUDA device is.
    packed = struct.pack(
        f"<Q{len(NONLINEAR_FIELDS)}{code}",
        pointer,
        *(float(scalars[name]) for name in NONLINEAR_FIELDS),
    )
    packed += bytes(-len(packed) % WORD_BYTES)
    return struct.unpack(f"<{len(packed) // WORD_BYTES}Q", packed)


def v_suffix(V) -> str:
    """Return the suffix of the twin that takes this potential.

    Args:
        V (array or None): The potential.

    Returns:
        str: Empty with no potential, ``REAL_V_SUFFIX`` for a real one and
            ``COMPLEX_V_SUFFIX`` for a complex one.

    """
    if V is None:
        return ""
    if V.dtype.kind == "c":
        return COMPLEX_V_SUFFIX
    return REAL_V_SUFFIX
