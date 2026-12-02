"""Draw the figures of backends.md's Performance Tips from their TikZ sources.

Run from anywhere:

    uv run python docs/make_performance_figures.py

Each docs/img/performance/<name>.tex is compiled with lualatex and its PDF
converted with pdftocairo to the <name>.svg beside it, which is what the page
shows: the docs build has no TeX. performance.sty holds the font and colours.
Each SVG records the digest of its sources, which tests/test_docs.py checks.
"""

import hashlib
import pathlib
import shutil
import subprocess
import sys
import tempfile

FIGURES = pathlib.Path(__file__).resolve().parent / "img" / "performance"
PREAMBLE = FIGURES / "performance.sty"
LATEX = ("lualatex", "-interaction=nonstopmode", "-halt-on-error")
TO_SVG = ("pdftocairo", "-svg")
LOG_TAIL_LINES = 20  # of a failed run's TeX log, where its error is
XML_DECLARATION_END = "?>\n"  # pdftocairo's first line ends here
DIGEST_COMMENT = "<!-- sources sha256: {} -->\n"


def source_digest(source):
    """Return the sha256 of a figure's .tex followed by the shared preamble."""
    return hashlib.sha256(source.read_bytes() + PREAMBLE.read_bytes()).hexdigest()


def compile_pdf(source, workdir):
    """Compile one TikZ source, its aux files in workdir; return the PDF.

    Exits with the tail of the TeX log if lualatex fails.
    """
    done = subprocess.run(
        [*LATEX, f"-output-directory={workdir}", source.name],
        cwd=FIGURES,
        check=False,
        stdout=subprocess.DEVNULL,
    )
    if done.returncode != 0:
        log = pathlib.Path(workdir) / source.with_suffix(".log").name
        tail = log.read_text(errors="replace").splitlines()[-LOG_TAIL_LINES:]
        sys.exit(f"lualatex failed on {source.name}:\n" + "\n".join(tail))
    else:
        return pathlib.Path(workdir) / source.with_suffix(".pdf").name


def write_svg(source, pdf):
    """Convert the PDF to the SVG beside its source, its digest after the XML line."""
    target = source.with_suffix(".svg")
    subprocess.run([*TO_SVG, pdf, target], check=True)
    head, end, body = target.read_text(encoding="utf-8").partition(XML_DECLARATION_END)
    comment = DIGEST_COMMENT.format(source_digest(source))
    target.write_text(head + end + comment + body, encoding="utf-8")
    return target


def main():
    """Rebuild every SVG, or exit naming the missing tool."""
    missing = [tool for tool in (LATEX[0], TO_SVG[0]) if shutil.which(tool) is None]
    if missing:
        sys.exit(f"not on PATH: {', '.join(missing)}")
    else:
        with tempfile.TemporaryDirectory() as workdir:
            for source in sorted(FIGURES.glob("*.tex")):
                print(write_svg(source, compile_pdf(source, workdir)).name)


if __name__ == "__main__":
    main()
