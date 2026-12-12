"""The generated kernel variants must be well-formed, on every dialect."""

import re
import struct
from pathlib import Path

import numpy as np
import pytest
from NLSE.kernels import cpu as cpu_kernels, templating

# These tests read the tree as text, which pytest-testmon does not follow.
pytestmark = pytest.mark.untraced

REPO = Path(__file__).parent.parent.parent
SOURCES = REPO / "NLSE" / "kernels"
# The loss limit |2 alpha dz| is a literal in four dialects, each beside its own
# comment; the CPU library holds the one value (kernels/cpu.py). Pattern per file.
_DEFINE_LIMIT = r"^#define NLSE_LOSS_SOLVED_LIMIT (\S+)$"
LOSS_LIMIT_LITERALS = {
    "MLX": (SOURCES / "mlx_kernels.py", r"^_LOSS_SOLVED_LIMIT = (\S+)$"),
    "OpenCL": (SOURCES / "cl_source" / "kernels.cl", _DEFINE_LIMIT),
    "CUDA": (SOURCES / "cuda_source" / "nonlinear_step.cuh", _DEFINE_LIMIT),
    "Metal": (REPO / "native" / "metal" / "kernels.metal", _DEFINE_LIMIT),
}

# Each dialect, as (template text, how it opens a kernel, pointer qualifier).
# The type each dialect's group reductions take the local id in (templating's LID).
LOCAL_ID_TYPES = {"OpenCL": "size_t", "CUDA": "int", "Metal": "int"}
# Each source builder with the dialects it has (radial_product has no Metal).
SOURCE_DIALECTS = [
    (source, dialect)
    for source in (
        templating.moments_source,
        templating.chi_source,
        templating.radial_source,
    )
    for dialect in sorted(LOCAL_ID_TYPES)
    if not (source is templating.radial_source and dialect == "Metal")
]
# A C cast applied to the local id, as in `(int)lid` or `(long) LOCAL_ID`.
LOCAL_ID_CAST = re.compile(r"\(\w[\w ]*\)\s*(?:lid|LOCAL_ID)\b")
# Each dialect's template before any expansion, as its backend reads it.
TEMPLATES = {
    "OpenCL": (SOURCES / "cl_source" / "kernels.cl").read_text(),
    "CUDA": templating.cuda_kernel_template(),
}
DIALECTS = {
    # The grid twins first, then OpenCL's increment twins, as kernels/cl.py and
    # kernels/cupy_kernels.py compile them.
    "OpenCL": (
        templating.expand_increment_blocks(
            templating.expand_grid_blocks(
                TEMPLATES["OpenCL"], "__kernel void", "OpenCL"
            ),
            "__kernel void",
            "__global ",
        ),
        "__kernel void",
        "__global ",
    ),
    "CUDA": (
        templating.expand_grid_blocks(TEMPLATES["CUDA"], "__global__ void", "CUDA"),
        "__global__ void",
        "",
    ),
}

SUFFIXES = ("", templating.REAL_V_SUFFIX, templating.COMPLEX_V_SUFFIX)

# kernels.cu's callers of the shared step, nlse_nonlinear_element, as written
# and as expanded: nl_prop's grid twin calls it too.
STEP_KERNELS = ("square_mod_nl_prop", "nl_prop")
STEP_TWINS = (*STEP_KERNELS, templating.GRID_PREFIX + "nl_prop")
# fft_callbacks.cu's, which reach it through OUT_OF_LINE.
STEP_CALLBACKS = (
    templating.NONLINEAR_CALLBACK,
    templating.INCREMENT_NONLINEAR_CALLBACK,
)
STEP = "nlse_nonlinear_element"
OUT_OF_LINE = "nlse_nonlinear_out_of_line"

# CUDA's math functions end in f at float and in nothing at double (CUDA Math
# API), so a double field calling the float form computes at float, silently.
MATH_SUFFIX = {"float": "f", "double": ""}
# The combined sine/cosine at double, which SINCOS_FUNC stands in for.
SINCOS = "sincos"
# A literal suffixed as a float, which a double expression would round through.
FLOAT_LITERAL = re.compile(r"(?<![\w.])\d+(?:\.\d*)?(?:[eE][-+]?\d+)?[fF]\b")

# struct's format code for each C scalar type (Python docs, struct module).
STRUCT_CODE = {"float": "f", "double": "d"}
# Scalars for the packing tests: distinct powers of two, exact at either width,
# so a field read in another's place shows as a different word.
SCALARS = {"dz": 0.25, "alpha": 0.5, "g": 2.0, "Isat": 8.0}
# A device address, in bytes, with bits set in both halves of its word.
POINTER = 0x7F00DEADBEE0

# The lossy step's limit and pass count, which each dialect writes for itself:
# how a Python module and a C source spell them. libnlse_cpu is the reference,
# as kernels/cpu.py reads it.
_PY_LOSS = (r"^_LOSS_SOLVED_LIMIT = (\S+)$", r"for _ in range\((\d+)\):")
_C_LOSS = (r"^#define NLSE_LOSS_SOLVED_LIMIT (\S+)$", r"pass < (\d+); \+\+pass")
LOSS_MODEL_COPIES = {
    "NLSE/kernels/mlx_kernels.py": _PY_LOSS,
    "NLSE/kernels/cuda_source/nonlinear_step.cuh": _C_LOSS,
    "NLSE/kernels/cl_source/kernels.cl": _C_LOSS,
    "native/metal/kernels.metal": _C_LOSS,
}


def expanded(dialect, fp="float", fp2="float2"):
    """Return a dialect's expanded source with its float types filled in."""
    template, decl, space = DIALECTS[dialect]
    # OpenCL's potentials come with their start, as kernels/cl.py compiles them.
    v_start = dialect == "OpenCL"
    source = templating.expand_v_blocks(template, decl, space, v_start=v_start)
    return source.replace("{{FP_TYPE}}", fp).replace("{{FP2_TYPE}}", fp2)


# The V macros are resolved by the device's C preprocessor, not by the Python
# expansion, so anything that inspects a signature has to resolve them first.
# The definitions are read back out of the generated source rather than
# restated here, so this cannot drift from what the compiler will see.
_DEFINE = re.compile(r"#define (V_ARG|V_PHASE|V_LOSS|V_PASS)\((.*?)\)(.*)")
_UNDEF = re.compile(r"#undef (V_ARG|V_PHASE|V_LOSS|V_PASS)")


def with_v_macros(source):
    """Return expanded source with the V macros applied, as a compiler would."""
    out, macros = [], {}
    for line in source.splitlines():
        if definition := _DEFINE.match(line):
            name, params, body = definition.groups()
            macros[name] = ([p.strip() for p in params.split(",")], body.strip())
            continue
        if _UNDEF.match(line):
            continue
        for name, (params, body) in macros.items():
            for call in re.finditer(rf"\b{name}\((.*?)\)", line):
                args = [a.strip() for a in call.group(1).split(",")]
                text = body
                for param, arg in zip(params, args):
                    text = re.sub(rf"\b{param}\b", arg, text)
                line = line.replace(call.group(0), text)
        out.append(line)
    return "\n".join(out)


def preprocessed(dialect, **kwargs):
    """Return a dialect's source with the V macros applied."""
    return with_v_macros(expanded(dialect, **kwargs))


def marked_bases(dialect):
    """Return the base name of every VBLOCK-marked kernel in a template."""
    template, decl, _ = DIALECTS[dialect]
    blocks = templating.VBLOCK.findall(template)
    return [
        names[0]
        for names in (templating.kernel_names(b, decl) for b in blocks)
        if names
    ]


def parts(dialect, pattern):
    """Return {kernel name: the text pattern captures} for each kernel."""
    decl = DIALECTS[dialect][1]
    return {
        m.group(1): m.group(2)
        for m in re.finditer(
            re.escape(decl) + pattern, preprocessed(dialect), re.DOTALL
        )
    }


def signatures(dialect):
    """Return {kernel name: its parameter list}."""
    return parts(dialect, r" (\w+)\((.*?)\)\s*\{")


def bodies(dialect):
    """Return {kernel name: its body}."""
    return parts(dialect, r" (\w+)\((.*?)\n\}")


@pytest.mark.parametrize("dialect", list(DIALECTS))
def test_every_marked_kernel_gets_three_twins(dialect):
    """A marked kernel must yield exactly its no-V, real-V and complex-V forms."""
    names = templating.kernel_names(expanded(dialect), DIALECTS[dialect][1])
    bases = marked_bases(dialect)
    assert bases, f"{dialect}: no VBLOCK-marked kernels found at all"

    for base in bases:
        for suffix in SUFFIXES:
            assert base + suffix in names, (
                f"{dialect}: {base} did not produce its {suffix or 'no-potential'} twin"
            )


@pytest.mark.parametrize("dialect", list(DIALECTS))
def test_generated_names_are_unique(dialect):
    """Two kernels sharing a name would silently shadow one another."""
    names = templating.kernel_names(expanded(dialect), DIALECTS[dialect][1])
    duplicates = sorted({n for n in names if names.count(n) > 1})
    assert not duplicates, f"{dialect}: kernels declared more than once: {duplicates}"


@pytest.mark.parametrize("dialect", list(DIALECTS))
def test_the_no_potential_twin_takes_no_potential(dialect):
    """Its signature must lose the parameter, not merely stop reading it."""
    sigs = signatures(dialect)
    for base in marked_bases(dialect):
        assert "V" not in sigs[base], (
            f"{dialect}: the no-potential twin of {base} still takes a V "
            f"parameter, so every caller has to pass one anyway:\n{sigs[base]}"
        )


@pytest.mark.parametrize("dialect", list(DIALECTS))
def test_the_complex_twin_widens_the_potential(dialect):
    """A complex V must arrive as the two-component type, not the scalar one."""
    sigs = signatures(dialect)
    for base in marked_bases(dialect):
        real = sigs[base + templating.REAL_V_SUFFIX]
        complex_ = sigs[base + templating.COMPLEX_V_SUFFIX]
        assert "float* V" in real and "float2* V" not in real, (
            f"{dialect}: the real twin of {base} does not take a real V:\n{real}"
        )
        assert "float2* V" in complex_, (
            f"{dialect}: the complex twin of {base} takes a real V, so the "
            f"gain/loss part would be read at the wrong width:\n{complex_}"
        )


@pytest.mark.parametrize("dialect", list(DIALECTS))
def test_the_no_potential_twin_drops_the_potential_terms(dialect):
    """With no potential, nothing of it may survive into the arithmetic."""
    for base, body in ((b, bodies(dialect)[b]) for b in marked_bases(dialect)):
        assert not re.search(r"\bV\d?\[", body), (
            f"{dialect}: {base}'s no-potential twin still reads a potential"
        )


@pytest.mark.parametrize("dialect", list(DIALECTS))
def test_the_macros_do_not_leak_past_their_block(dialect):
    """Every definition must be matched by an undefine.

    A macro left defined would silently change the next kernel in the file.
    """
    source = expanded(dialect)
    for macro in ("V_ARG", "V_PHASE", "V_LOSS", "V_PASS"):
        assert source.count(f"#define {macro}") == source.count(f"#undef {macro}"), (
            f"{dialect}: {macro} is defined more often than it is undefined, so "
            f"it leaks past the block that wanted it"
        )


def test_opencl_hands_no_potential_on_as_a_pointer():
    """An OpenCL potential is a buffer and its start, so V_PASS is CUDA's alone."""
    assert "V_PASS" not in expanded("OpenCL"), (
        "OpenCL defines V_PASS, a pointer into a potential's buffer, which no "
        "OpenCL kernel can take"
    )


@pytest.mark.parametrize("dialect", list(DIALECTS))
def test_templates_use_only_known_placeholders(dialect):
    """A placeholder nobody substitutes reaches the device compiler verbatim."""
    unknown = set(templating.PLACEHOLDER.findall(DIALECTS[dialect][0]))
    unknown -= templating.PLACEHOLDERS
    assert not unknown, (
        f"{dialect}: the template uses placeholders no backend fills in: "
        f"{sorted(unknown)}"
    )


@pytest.mark.parametrize("dialect", list(DIALECTS))
def test_the_block_markers_are_consumed(dialect):
    """Expansion must leave no marker behind."""
    source = expanded(dialect)
    for marker in ("VBLOCK}}", "GRID_BLOCK}}"):
        assert marker not in source, (
            f"{dialect}: a {marker} marker survived expansion, so its block was "
            f"never matched -- check that every marker is paired"
        )


# The kernels kernels.cl marks with INCREMENT_BLOCK, which complex64's split
# step calls through their increment twins (kernels/cl.py).
INCREMENT_BASES = ("square_mod_nl_prop", "coupled_nl_prop_c")
# What a twin gains over its plain one: the buffer, and one add per read field.
INCREMENT_LINES = re.compile(r"\n.*\bincrement\b.*")


def test_the_increment_markers_are_consumed():
    """No INCREMENT_BLOCK marker, INCREMENT_ARG or INCREMENT_ADD line is left."""
    source = expanded("OpenCL")
    assert "INCREMENT_BLOCK}}" not in source
    assert not templating.INCREMENT_ARG.search(source)
    assert not templating.INCREMENT_ADD.search(source)


@pytest.mark.parametrize("base", INCREMENT_BASES)
@pytest.mark.parametrize("suffix", SUFFIXES)
def test_an_increment_twin_is_its_plain_twin_plus_the_add(base, suffix):
    """The two differ only in the lines that take and add the increment."""
    sigs, bodies_ = signatures("OpenCL"), bodies("OpenCL")
    twin = templating.INCREMENT_PREFIX + base + suffix
    assert "__global const float2* increment," in sigs[twin]
    assert "increment" not in sigs[base + suffix] + bodies_[base + suffix]
    assert re.search(r"\w+ \+= increment\[", bodies_[twin])
    assert INCREMENT_LINES.sub("", bodies_[twin]) == bodies_[base + suffix]


# The kernels kernels.cl and kernels.cu mark with GRID_BLOCK, each with the terms
# its grid twin reads as grids; a marker line, as the source writes one.
GRID_BASES = {
    "nl_prop": ("alpha", "g", "Isat"),
    "nl_prop_c": ("alpha", "g11", "g12", "Isat1", "Isat2"),
    "rk4_nl_rhs": ("alpha", "g", "Isat"),
    "square_mod_rk4_stage": ("alpha", "g", "Isat"),
    "rk4_nl_rhs_c": ("alpha", "g11", "g12", "Isat1", "Isat2"),
}
GRID_MARKER = re.compile(r"^// \{\{(END_)?GRID_BLOCK\}\}.*\n", re.MULTILINE)
# How a grid twin takes a term and reads it, by dialect, as replacements for the
# term's name at float: OpenCL a buffer and its start, read as V is; CUDA a
# pointer at the member's first point, read at the thread.
GRID_TERMS = {
    "OpenCL": (
        r"__global const float* \1, const int \1_start",
        r"\1[\1_start + idx - (int)get_global_offset(0)]",
    ),
    "CUDA": (r"const float* \1", r"\1[idx]"),
}


def dialect_kernels(dialect, template):
    """Return {kernel name: its whole text} of a dialect's expansion of a template.

    As the backend compiles it: grid twins, increment twins (none in CUDA's
    template), then potential twins, OpenCL's with their start.
    """
    _, decl, space = DIALECTS[dialect]
    source = templating.expand_v_blocks(
        templating.expand_increment_blocks(
            templating.expand_grid_blocks(template, decl, dialect), decl, space
        ),
        decl,
        space,
        v_start=dialect == "OpenCL",
    )
    return dict(re.findall(re.escape(decl) + r" (\w+)(\(.*?\n\})", source, re.DOTALL))


@pytest.mark.parametrize("dialect", list(DIALECTS))
def test_a_grid_block_leaves_every_other_kernel_as_written(dialect):
    """The GRID_BLOCK markers add the grid twins and change no byte of the rest."""
    template = TEMPLATES[dialect]
    marked, plain = (
        dialect_kernels(dialect, template),
        dialect_kernels(dialect, GRID_MARKER.sub("", template)),
    )
    added = {name for name in marked if name.startswith(templating.GRID_PREFIX)}
    assert added == {
        templating.GRID_PREFIX + base + suffix
        for base in GRID_BASES
        for suffix in SUFFIXES
    }
    assert {name: marked[name] for name in marked.keys() - added} == plain


@pytest.mark.parametrize("dialect", list(DIALECTS))
@pytest.mark.parametrize("base", GRID_BASES)
@pytest.mark.parametrize("suffix", SUFFIXES)
def test_a_grid_twin_reads_each_term_at_the_work_item(dialect, base, suffix):
    """A grid twin is its plain twin, comments aside, each term a grid read per item."""
    sigs, bodies_ = signatures(dialect), bodies(dialect)
    twin, terms = templating.GRID_PREFIX + base + suffix, "|".join(GRID_BASES[base])
    taken, read = GRID_TERMS[dialect]
    assert sigs[twin] == re.sub(rf"const float ({terms})\b", taken, sigs[base + suffix])
    plain = templating.COMMENT_LINE.sub("", bodies_[base + suffix]).split("{\n", 1)[1]
    got = bodies_[twin].split("{\n", 1)[1]
    assert got == re.sub(rf"\b({terms})\b", read, plain)


def element_overloads(source):
    """Return {signature: body} of each nlse_nonlinear_element overload."""
    pattern = r"__device__ inline \w+ nlse_nonlinear_element\((.*?)\)\s*\{(.*?)\n\}"
    return dict(re.findall(pattern, source, re.DOTALL))


def test_the_shared_step_has_one_overload_per_potential():
    """The step's three forms are told apart by V alone, as overloads."""
    overloads = element_overloads(preprocessed("CUDA"))
    assert len(overloads) == len(SUFFIXES), (
        f"expected {len(SUFFIXES)} overloads, found {len(overloads)}"
    )
    none = [s for s in overloads if not re.search(r"\bV\b", s)]
    real = [s for s in overloads if "float* V" in s]
    complex_ = [s for s in overloads if "float2* V" in s]
    assert len(none) == len(real) == len(complex_) == 1, (
        f"the overloads do not take no V, a real V and a complex V once each: "
        f"{list(overloads)}"
    )
    assert not re.search(r"\bV\d?\[", overloads[none[0]]), (
        "the no-potential overload still reads a potential"
    )


def test_the_step_is_written_once():
    """kernels.cu and fft_callbacks.cu call the step rather than restating it."""
    kernels = code_of((SOURCES / "cuda_source" / "kernels.cu").read_text())
    callbacks = code_of(templating.CALLBACK_SOURCE.read_text())
    assert "nlse_loss_factor(" not in kernels, "kernels.cu restates the step"
    assert "nlse_loss_factor(" not in callbacks, "fft_callbacks.cu restates the step"
    assert kernels.count("nlse_nonlinear_element(") == len(STEP_KERNELS), (
        f"{' and '.join(STEP_KERNELS)} should each call the shared step once"
    )
    assert callbacks.count("nlse_nonlinear_element(") == 1, (
        f"{OUT_OF_LINE}, which the nonlinear store callbacks call, should call "
        "the shared step once"
    )


def step_calls(source, decl, callee):
    """Return {function name: the arguments it hands ``callee``}, per caller."""
    calls = {}
    pattern = re.escape(decl) + r" (\w+)\((.*?)\n\}"
    for name, text in re.findall(pattern, source, re.DOTALL):
        call = re.search(callee + r"\((.*?)\);", text, re.DOTALL)
        if call:
            calls[name] = call.group(1)
    return calls


@pytest.mark.parametrize(
    "source,decl,bases,callee",
    [
        (preprocessed("CUDA"), DIALECTS["CUDA"][1], STEP_TWINS, STEP),
        (
            with_v_macros(templating.store_callbacks_source("complex64")),
            templating.CALLBACK_DECL,
            STEP_CALLBACKS,
            OUT_OF_LINE,
        ),
    ],
    ids=["kernels", "callbacks"],
)
def test_each_twin_hands_the_step_its_potential(source, decl, bases, callee):
    """A twin that takes a potential must pass it on, and one without, none."""
    calls = step_calls(source, decl, callee)
    assert set(calls) == {base + suffix for base in bases for suffix in SUFFIXES}
    for base in bases:
        assert not re.search(r"\bV\b", calls[base]), (
            f"{base} hands the step a potential it does not take: {calls[base]}"
        )
        real = calls[base + templating.REAL_V_SUFFIX]
        assert "(const float*)(" in real, (
            f"the real twin of {base} does not hand the step its potential: {real}"
        )
        complex_ = calls[base + templating.COMPLEX_V_SUFFIX]
        assert "(const float2*)(" in complex_, (
            f"the complex twin of {base} does not hand the step its potential "
            f"as a complex one: {complex_}"
        )


def test_the_out_of_line_step_hands_on_its_potential():
    """Between a callback and the step: each overload passes on the V it takes."""
    source = with_v_macros(templating.store_callbacks_source("complex64"))
    pattern = rf"__device__ __noinline__ \w+ {OUT_OF_LINE}\((.*?)\)\s*\{{(.*?)\n\}}"
    overloads = re.findall(pattern, source, re.DOTALL)
    assert len(overloads) == len(SUFFIXES), f"found {len(overloads)} overloads"
    for params, body in overloads:
        call = re.search(STEP + r"\((.*?)\);", body, re.DOTALL).group(1)
        taken = re.search(r"const (\w+)\* V", params)
        if taken is None:
            assert not re.search(r"\bV\b", call), f"no V taken, one passed: {call}"
        else:
            assert f"(const {taken.group(1)}*)(V)" in call, (
                f"takes a {taken.group(1)} potential and does not pass it on: {call}"
            )


def cuda_source(dtype):
    """Return every CUDA source at a width, kernels and callbacks, sans comments."""
    kernels = templating.expand_v_blocks(*DIALECTS["CUDA"][:2])
    return code_of(
        templating.fill_types(kernels, dtype, "CUDA")
        + templating.store_callbacks_source(dtype)
    )


@pytest.mark.parametrize("dtype", list(templating.FLOAT_TYPES["CUDA"]))
def test_each_width_calls_its_own_math(dtype):
    """A double field must call no float function, and a float one no double."""
    fp = templating.FLOAT_TYPES["CUDA"][dtype]["FP_TYPE"]
    other = next(suffix for name, suffix in MATH_SUFFIX.items() if name != fp)
    templates = (
        templating.cuda_kernel_template() + templating.CALLBACK_SOURCE.read_text()
    )
    functions = {*re.findall(r"(\w+)\{\{FP_SUFFIX\}\}", templates), SINCOS}
    code = cuda_source(dtype)
    for function in sorted(functions):
        assert re.search(rf"\b{function}{MATH_SUFFIX[fp]}\(", code), (
            f"{dtype}: {function} is never called in its {fp} form"
        )
        assert not re.search(rf"\b{function}{other}\(", code), (
            f"{dtype}: {function}{other} computes a {fp} field at the other width"
        )


def test_a_double_field_has_no_float_literal():
    """A float literal in a double expression rounds it through float."""
    dtype = next(
        n for n, t in templating.FLOAT_TYPES["CUDA"].items() if t["FP_TYPE"] == "double"
    )
    literal = FLOAT_LITERAL.search(cuda_source(dtype))
    assert literal is None, f"{dtype} source holds the float literal {literal}"


@pytest.mark.parametrize("dialect", list(templating.FLOAT_TYPES))
def test_a_width_without_source_is_refused(dialect):
    """A float32 field has no kernels to fill in, in either dialect."""
    with pytest.raises(ValueError, match=f"no {dialect} source for a float32"):
        templating.fill_types("{{FP_TYPE}}", np.float32, dialect)


def test_an_unknown_dialect_is_refused():
    """A dialect no float types are written for names the ones there are."""
    with pytest.raises(ValueError, match="no float types for 'Vulkan'"):
        templating.fill_types("{{FP_TYPE}}", np.complex64, "Vulkan")


# The cuFFT store callbacks are the same idea one step further out: text
# substituted here, compiled by nvrtc inside cuFFT, and so reachable by no
# local test on a machine without an NVIDIA card. They are not in DIALECTS
# because they declare no kernel -- a callback is a __device__ function.


def code_of(source):
    """Return the source without its comments."""
    return re.sub(r"//[^\n]*", "", source)


# Every symbol cuFFT may be asked to link, from the source.
CALLBACK_SYMBOLS = [
    *templating.STORE_CALLBACKS.values(),
    templating.SEPARABLE_CALLBACK,
    templating.INCREMENT_CALLBACK,
    templating.INCREMENT_SEPARABLE_CALLBACK,
    *(base + suffix for base in STEP_CALLBACKS for suffix in SUFFIXES),
]


@pytest.mark.parametrize(
    "dtype,element", [("complex64", "float2"), ("complex128", "double2")]
)
def test_the_callbacks_are_generated_at_both_widths(dtype, element):
    """A field's width must reach every callback's element type."""
    code = code_of(templating.store_callbacks_source(dtype))
    assert element in code, f"{dtype} did not substitute {element}"
    other = "double2" if element == "float2" else "float2"
    assert other not in code, (
        f"{dtype} left {other} in the source, so one width's callback carries "
        f"the other's arithmetic"
    )
    for symbol in CALLBACK_SYMBOLS:
        assert f"__device__ void {symbol}(" in code, (
            f"the source does not define {symbol}, which is a name cuFFT is "
            f"asked to link"
        )


def test_the_callback_names_are_distinct():
    """Two callbacks sharing a name would leave one unreachable."""
    assert len(set(CALLBACK_SYMBOLS)) == len(CALLBACK_SYMBOLS), CALLBACK_SYMBOLS
    names = templating.kernel_names(
        templating.store_callbacks_source("complex64"), templating.CALLBACK_DECL
    )
    duplicates = sorted({n for n in names if names.count(n) > 1})
    assert not duplicates, f"callbacks declared more than once: {duplicates}"


def test_only_the_batched_callback_wraps_the_propagator():
    """Only the batched store callback takes the propagator index modulo."""
    source = templating.store_callbacks_source("complex64")
    bodies = {
        b.split("(", 1)[0]: b for b in code_of(source).split("__device__ void ")[1:]
    }
    direct = bodies[templating.STORE_CALLBACKS[False]]
    wrapped = bodies[templating.STORE_CALLBACKS[True]]
    assert "%" not in direct, (
        "the direct callback wraps the propagator, which costs a remainder per "
        "element to compute an index it already had"
    )
    assert "%" in wrapped, "the batched callback does not wrap the propagator"


@pytest.mark.parametrize(
    "path",
    [
        templating.CALLBACK_SOURCE,
        templating.NONLINEAR_SOURCE,
        templating.MOMENTS_SOURCE,
        templating.CHI_SOURCE,
    ],
)
def test_the_callback_source_uses_only_known_placeholders(path):
    """A placeholder nobody fills in reaches nvrtc verbatim."""
    unknown = set(templating.PLACEHOLDER.findall(path.read_text()))
    unknown -= templating.PLACEHOLDERS
    assert not unknown, (
        f"{path.name} uses placeholders no backend fills in: {sorted(unknown)}"
    )


def nonlinear_struct(dtype):
    """Return NlseNonlinear's fields as rendered at a width, as (type, name)."""
    code = code_of(templating.store_callbacks_source(dtype))
    body = re.search(r"struct NlseNonlinear \{(.*?)\};", code, re.DOTALL).group(1)
    return re.findall(r"(\w+) \*?(\w+);", body)


@pytest.mark.parametrize("dtype", list(templating.FLOAT_TYPES["CUDA"]))
def test_the_words_are_the_struct_the_callback_reads(dtype):
    """nonlinear_words packs the bytes of the rendered NlseNonlinear struct."""
    pointer, *scalars = nonlinear_struct(dtype)
    fp = templating.FLOAT_TYPES["CUDA"][dtype]["FP_TYPE"]
    assert pointer == ("void", "V"), f"NlseNonlinear opens with {pointer}"
    assert {kind for kind, _ in scalars} == {fp}, f"{dtype}: {scalars}"
    expected = struct.pack(
        f"<Q{len(scalars)}{STRUCT_CODE[fp]}",
        POINTER,
        *(SCALARS[name] for _, name in scalars),
    )
    expected += bytes(-len(expected) % templating.WORD_BYTES)
    words = templating.nonlinear_words(POINTER, dtype, **SCALARS)
    assert struct.pack(f"<{len(words)}Q", *words) == expected, (
        f"{dtype}: the words do not hold {[name for _, name in scalars]} in order"
    )


def test_info_words_bounds_the_block_everywhere():
    """The static_assert, _WRITE_INFO and the widest struct agree on its size."""
    words = templating.INFO_WORDS
    code = code_of(templating.store_callbacks_source("complex128"))
    for name in ("NlseNonlinear", "NlseIncrementNonlinear", "NlseIncrementSeparable"):
        bound = re.search(rf"sizeof\({name}\) <= (\d+) \*", code)
        assert bound is not None and int(bound.group(1)) == words, (
            f"the static_assert bounds {name} by {bound and bound.group(1)} "
            f"words, not INFO_WORDS = {words}"
        )
    source = templating.WRITE_INFO_SOURCE
    assert re.findall(r"const unsigned long long (w\d+)", source) == [
        f"w{i}" for i in range(words)
    ]
    assert re.findall(r"info\[(\d+)\] = w(\d+);", source) == [
        (str(i), str(i)) for i in range(words)
    ]
    # NlseIncrementNonlinear: NlseNonlinear's words, then the field's address
    widest = templating.nonlinear_words(POINTER, "complex128", **SCALARS)
    assert len(widest) + 1 == words, "INFO_WORDS is not the widest struct's size"


class _DeviceScalar:
    """Stand-in for a 0-d CuPy array: a number to float(), refused by NumPy."""

    def __init__(self, value):
        self.value = value

    def __float__(self):
        """Return the number, as CuPy does by copying it to the host."""
        return self.value

    def __array__(self, *args, **kwargs):
        """Refuse, as CuPy does."""
        raise TypeError("Implicit conversion to a NumPy array is not allowed")


def test_a_device_scalar_packs_as_its_value():
    """n2 given as an array reaches the step as a 0-d device array."""
    device = {name: _DeviceScalar(value) for name, value in SCALARS.items()}
    assert templating.nonlinear_words(
        POINTER, "complex64", **device
    ) == templating.nonlinear_words(POINTER, "complex64", **SCALARS)


def test_the_words_take_exactly_the_fields():
    """A scalar missing, or one the struct has no field for, is an error."""
    missing = {name: SCALARS[name] for name in templating.NONLINEAR_FIELDS[1:]}
    with pytest.raises(ValueError, match="NlseNonlinear holds"):
        templating.nonlinear_words(POINTER, "complex64", **missing)


def test_an_unsupported_width_has_no_callback():
    """A real field is not something cuFFT transforms here; say so."""
    with pytest.raises(ValueError, match="float32"):
        templating.store_callbacks_source("float32")


class _Potential:
    """Stand-in for an array: v_suffix reads its dtype and nothing else."""

    def __init__(self, dtype):
        self.dtype = np.dtype(dtype)


@pytest.mark.parametrize(
    "V,suffix",
    [
        (None, ""),
        (_Potential("float32"), templating.REAL_V_SUFFIX),
        (_Potential("complex64"), templating.COMPLEX_V_SUFFIX),
    ],
)
def test_v_suffix_names_the_twin_a_potential_needs(V, suffix):
    """The kernels and the callbacks pick their twin by the same rule."""
    assert templating.v_suffix(V) == suffix


@pytest.mark.parametrize("path", LOSS_MODEL_COPIES)
def test_each_dialect_carries_the_cpu_loss_model(path):
    """A dialect's limit and pass count are the CPU kernels'.

    Read as text: the CuPy and MLX modules do not import everywhere, and a
    copy that drifted would otherwise show only on the device it runs on.

    Args:
        path (str): The source, from the repository's root.
    """
    limit_pattern, passes_pattern = LOSS_MODEL_COPIES[path]
    source = (REPO / path).read_text()
    limits = [float(x) for x in re.findall(limit_pattern, source, re.MULTILINE)]
    passes = [int(x) for x in re.findall(passes_pattern, source)]
    assert limits == [cpu_kernels._LOSS_SOLVED_LIMIT], (
        f"{path} solves the lossy step up to {limits} where kernels/cpu.py "
        f"stops at {cpu_kernels._LOSS_SOLVED_LIMIT}"
    )
    assert passes == [cpu_kernels._LOSS_PASSES], (
        f"{path} iterates the loss {passes} times where kernels/cpu.py takes "
        f"{cpu_kernels._LOSS_PASSES} passes"
    )


@pytest.mark.parametrize("dialect", LOSS_LIMIT_LITERALS)
def test_the_loss_limit_literal_equals_the_cpu_value(dialect):
    """Each dialect's copy of the loss limit must be the CPU library's value."""
    path, pattern = LOSS_LIMIT_LITERALS[dialect]
    match = re.search(pattern, path.read_text(), re.MULTILINE)
    assert match is not None, f"{dialect}: no loss limit literal in {path.name}"
    assert float(match.group(1)) == cpu_kernels._LOSS_SOLVED_LIMIT, (
        f"{dialect}: {match.group(1)} in {path.name}, CPU has "
        f"{cpu_kernels._LOSS_SOLVED_LIMIT}"
    )


def test_the_native_metal_chi_words_are_templating_s():
    """kernels.metal defines chi_medium.h's words as chi_source does for Metal."""
    source = templating.chi_source(np.complex64, "Metal").splitlines()
    words = "".join(
        f"{line.rstrip()}\n" for line in source if line.startswith("#define")
    )
    assert words in (REPO / "native" / "metal" / "kernels.metal").read_text()


@pytest.mark.parametrize(("source", "dialect"), SOURCE_DIALECTS)
def test_a_group_reduction_takes_its_dialect_s_local_id(source, dialect):
    """Each dialect names the type the shared reductions take the local id in."""
    words = source(np.complex64, dialect)
    assert f"#define LID {LOCAL_ID_TYPES[dialect]}\n" in words
    assert "LID lid, int local_size" in words


def test_radial_source_refuses_metal():
    """MLX applies the Hankel matrix itself: radial_product.h has no Metal."""
    with pytest.raises(ValueError, match="no radial_product"):
        templating.radial_source(np.complex64, "Metal")


@pytest.mark.parametrize(
    "source",
    [templating.moments_source, templating.chi_source, templating.radial_source],
)
def test_opencl_casts_no_local_id_past_a_barrier(source):
    """PoCL 6.0 can lose a cast of the local id across a barrier."""
    words = source(np.complex64, "OpenCL")
    assert "#define LOCAL_ID get_local_id(0)\n" in words
    past_the_first_barrier = words.split("SYNC();", 1)[1]
    assert LOCAL_ID_CAST.search(past_the_first_barrier) is None
