"""Export notebooks to small, script-free HTML pages in docs/ (served by GitHub Pages).

    pip install nbconvert pillow
    python tools/export_html.py                                  # all in notebooks/ that already have a page
    python tools/export_html.py notebooks/power_analysis.ipynb   # one or more notebooks

Uses the outputs saved in the notebook, so run the notebook first.
"""
import base64
import io
import re
import sys
from pathlib import Path

import nbformat
from nbconvert import HTMLExporter
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent


def shrink(match):
    raw = base64.b64decode(re.sub(r"\s|&#10;", "", match[1]))
    out = io.BytesIO()
    Image.open(io.BytesIO(raw)).convert("RGB").quantize(64, dither=0).save(out, "PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(out.getvalue()).decode()


def export(path):
    nb = nbformat.read(path, 4)
    html, _ = HTMLExporter().from_notebook_node(nb)
    html = re.sub(r"<script\b.*?</script>", "", html, flags=re.S)
    html = re.sub(r'data:image/png;base64,([^"]+)', shrink, html)
    title = nb.cells[0].source.splitlines()[0].lstrip("# ")
    html = re.sub(r"<title>.*?</title>", f"<title>{title}</title>", html, count=1, flags=re.S)
    target = ROOT / "docs" / f"{path.stem}.html"
    target.write_text(html, encoding="utf8")
    print(target.relative_to(ROOT), f"{len(html) / 1e6:.2f} MB")


if __name__ == "__main__":
    paths = [Path(p) for p in sys.argv[1:]]
    if not paths:
        paths = [p for p in sorted((ROOT / "notebooks").glob("*.ipynb")) if (ROOT / "docs" / f"{p.stem}.html").exists()]
    for p in paths:
        export(p)
