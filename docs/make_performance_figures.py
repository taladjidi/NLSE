"""Draw the figures of backends.md's Performance Tips from their TikZ sources.

Run from anywhere:

    python docs/make_performance_figures.py

Each docs/img/performance/<name>.tex is compiled with lualatex and its PDF
converted with pdftocairo to the <name>.svg beside it, which is what the page
shows: the docs build has no TeX. performance.sty holds the font and colours.
"""

import pathlib
import shutil
import subprocess
import sys
import tempfile

FIGURES = pathlib.Path(__file__).resolve().parent / "img" / "performance"
LATEX = ("lualatex", "-interaction=nonstopmode", "-halt-on-error")
TO_SVG = ("pdftocairo", "-svg")


def compile_pdf(source, workdir):
    """Compile one TikZ source, its aux files in workdir; return the PDF."""
    subprocess.run(
        [*LATEX, f"-output-directory={workdir}", source.name],
        cwd=FIGURES,
        check=True,
        stdout=subprocess.DEVNULL,
    )
    return pathlib.Path(workdir) / source.with_suffix(".pdf").name


def main():
    """Rebuild every SVG, or exit naming the missing tool."""
    missing = [tool for tool in (LATEX[0], TO_SVG[0]) if shutil.which(tool) is None]
    if missing:
        sys.exit(f"not on PATH: {', '.join(missing)}")
    with tempfile.TemporaryDirectory() as workdir:
        for source in sorted(FIGURES.glob("*.tex")):
            pdf = compile_pdf(source, workdir)
            subprocess.run([*TO_SVG, pdf, source.with_suffix(".svg")], check=True)
            print(source.with_suffix(".svg").name)


if __name__ == "__main__":
    main()
