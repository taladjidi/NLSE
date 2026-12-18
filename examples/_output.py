"""Where the example scripts put what they produce, and the runs they keep.

Resolved from this file's location, so it does not depend on the working
directory the script is run from.
"""

import functools
import hashlib
import os
import subprocess
from pathlib import Path

import NLSE
import numpy as np

OUTPUT_DIR = Path(__file__).resolve().parent / "output"
# Hex digits of the inputs' digest a cached run's file name carries.
DIGEST_DIGITS = 16
# The trees whose files, unless git ignores them, a kept run depends on: the
# package and the sources of its native libraries.
SOURCE_TREES = ("NLSE", "native")
# A line that starts with this stays out of the digest: a release reruns nothing.
VERSION_LINE = b"__version__ ="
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


def checkout_sources(repo):
    """Return the files git does not ignore under the source trees of a checkout.

    Args:
        repo (Path): The checkout's root.

    Returns:
        list: The files on disk, tracked or new, sorted; empty where git lists
        none (an archive, an installed wheel, a machine without git).
    """
    try:
        listed = subprocess.run(
            [
                "git",
                "-C",
                str(repo),
                "ls-files",
                "-z",
                "-c",
                "-o",
                "--exclude-standard",
                "--",
                *SOURCE_TREES,
            ],
            capture_output=True,
        ).stdout
    except FileNotFoundError:
        return []
    paths = {repo / os.fsdecode(name) for name in listed.split(b"\0") if name}
    return sorted(path for path in paths if path.is_file())


def source_bytes(path):
    """Return a file's bytes without its version line.

    Args:
        path (Path): The file.

    Returns:
        bytes: The contents, less every line that starts with ``VERSION_LINE``.
    """
    lines = path.read_bytes().splitlines(keepends=True)
    return b"".join(line for line in lines if not line.startswith(VERSION_LINE))


def sources_digest(package):
    """Return a digest of the sources of the package in a directory.

    In a checkout these are the files git does not ignore, as they are on disk: an
    ignored file (a cache, a stale library) changes nothing. Elsewhere they are
    every file of the package.

    Args:
        package (Path): The package's directory, ``NLSE/``.

    Returns:
        bytes: SHA-256 over the sources, by sorted path, version line left out.
    """
    paths = checkout_sources(package.parent) or sorted(
        path
        for path in package.rglob("*")
        if path.is_file() and "__pycache__" not in path.parts
    )
    return hashlib.sha256(b"".join(map(source_bytes, paths))).digest()


@functools.cache
def package_digest():
    """Return a digest of the installed NLSE package's sources.

    A fix to a solver or a kernel keeps the version: the files decide.

    Returns:
        bytes: The digest ``sources_digest`` gives for the package.
    """
    return sources_digest(Path(NLSE.__file__).parent)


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
