"""Where the example scripts put what they produce, and the runs they keep.

Resolved from this file's location, so it does not depend on the working
directory the script is run from.
"""

import functools
import hashlib
from pathlib import Path

import NLSE
import numpy as np

OUTPUT_DIR = Path(__file__).resolve().parent / "output"
# Hex digits of the inputs' digest a cached run's file name carries.
DIGEST_DIGITS = 16
# m^2: sigma_vc the lab profiles were fitted with, alkalichi's default before
# its ebd268a (which took 1.0e-18, Rb self-diffusion)
VELOCITY_CHANGING_CROSS_SECTION = 2.5e-17


def output_path(name: str) -> Path:
    """Return the path to write ``name`` to, creating the directory.

    Args:
        name (str): File name, without a directory.

    Returns:
        Path: Absolute path inside ``examples/output``.
    """
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    return OUTPUT_DIR / name


def files_digest(paths):
    """Return a digest of these files' bytes, in the order given.

    Args:
        paths (iterable): Paths of the files.

    Returns:
        bytes: SHA-256 over the files' contents.
    """
    digest = hashlib.sha256()
    for path in paths:
        digest.update(Path(path).read_bytes())
    return digest.digest()


@functools.cache
def package_digest():
    """Return a digest of the installed NLSE package, sources and libraries.

    A fix to a solver or a kernel keeps the version: the files decide.

    Returns:
        bytes: SHA-256 over every file of the package, by sorted path.
    """
    root = Path(NLSE.__file__).parent
    return files_digest(
        path
        for path in sorted(root.rglob("*"))
        if path.is_file() and "__pycache__" not in path.parts
    )


def cache_path(name, inputs, context=b""):
    """Return where a run is kept, under a digest of its inputs and the package.

    Args:
        name (str): The file name's stem, the page's name.
        inputs (tuple): Every number the run depends on.
        context (bytes): Whatever else the run depends on, such as a digest
            of the page's own source or the backend's name; empty by default.

    Returns:
        Path: An ``.npz`` in ``examples/output``.
    """
    digest = hashlib.sha256(
        package_digest() + context + np.array(inputs, dtype=np.float64).tobytes()
    )
    return output_path(f"{name}_{digest.hexdigest()[:DIGEST_DIGITS]}.npz")


def cached_run(path, run, *args):
    """Return ``run(*args)``, from disk if it is kept at ``path``.

    The file is written under another name and moved, so an interrupted run
    leaves no half file.

    Args:
        path (Path): Where the run is kept, from ``cache_path``.
        run (callable): Returns the run's results as a dict of arrays.
        *args: What ``run`` takes.

    Returns:
        dict: As ``run`` returns it.
    """
    if path.exists():
        with np.load(path) as stored:
            return dict(stored)
    result = run(*args)
    partial = path.with_suffix(".partial.npz")
    np.savez(partial, **result)
    partial.replace(path)
    return result
