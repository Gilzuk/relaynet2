"""Build the research web page for the IEEE paper into docs/.

Usage, from anywhere:
    python paper/ieee/site/build_site.py          # write docs/
    python paper/ieee/site/build_site.py --check  # exit 1 if docs/ is stale

The page is generated, never edited by hand. Its inputs are
  - paper/ieee/site/template.html          the page text and layout;
  - paper/ieee/main.tex                    abstract and keywords, copied verbatim;
  - paper/ieee/figures/stream_values.tex   streaming macros ({{st:Name}});
  - paper/ieee/figures/stream_table.tex    rows of Table 14;
  - paper/ieee/main.pdf, supplementary.pdf copied to docs/paper/, page counts;
  - the figure PDFs in FIGURES            rendered to docs/figures/*.png.

Every number in the visible text of the page, outside the generated table and
the code blocks, must occur in the paper sources; the build fails otherwise.
The page records the SHA-256 of each input, so --check detects a page that lags
a rebuilt paper or figure.
"""
import hashlib
import html
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PAPER = ROOT / "paper/ieee"
SITE = PAPER / "site"
OUT = ROOT / "docs"
T200 = "supplementary/dfe_study/transfer200"

FIGURES = {  # served name -> source PDF (repository-relative)
    "ber_bounds": f"{T200}/BER_bounds.pdf",
    "coded": f"{T200}/coded.pdf",
    "robot_route": f"{T200}/robot_route.pdf",
    "qos_front": "paper/ieee/figures/qos_front.pdf",
    "stream_snr": "paper/ieee/figures/stream_snr.pdf",
}
PDFS = {"main.pdf": "paper/ieee/main.pdf", "supplementary.pdf": "paper/ieee/supplementary.pdf"}
DPI = 220
# Branch that the page's repository links and clone command point at. It must be the
# branch GitHub Pages serves docs/ from; set it to "main" once the paper is merged there.
REF = "claude/porting-md-file-l6xzsr"
REPO = "https://github.com/Gilzuk/relaynet2"
# Sources whose numbers the page text may quote.
NUMBER_SOURCES = ["paper/ieee/main.tex", "paper/ieee/supplementary.tex",
                  "paper/ieee/figures/stream_values.tex", "paper/ieee/figures/stream_table.tex"]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def latex_inline(s):
    """Convert the small LaTeX subset used in the abstract to HTML; fail on anything else."""
    s = html.escape(s, quote=False)
    s = re.sub(r"\$10\^\{(-?\d+)\}\$", lambda m: f"10<sup>{m.group(1).replace('-', '&minus;')}</sup>", s)
    s = s.replace("\\%", "%").replace("---", "&mdash;").replace("--", "&ndash;").replace("~", "&nbsp;")
    s = s.replace("$-$", "&minus;")
    if "\\" in s or "$" in s or "{" in s:
        raise SystemExit(f"unconverted LaTeX in: {s[:120]}")
    return s


def paper_text():
    tex = (PAPER / "main.tex").read_text()
    abstract = re.search(r"\\begin\{abstract\}\n(.*?)\n\\end\{abstract\}", tex, re.S).group(1)
    keywords = re.search(r"\\begin\{IEEEkeywords\}\n(.*?)\n\\end\{IEEEkeywords\}", tex, re.S).group(1)
    title = re.search(r"\\title\{(.*?)\}", tex).group(1)
    return latex_inline(title), latex_inline(abstract.strip()), latex_inline(keywords.strip())


def stream_macros():
    text = (PAPER / "figures/stream_values.tex").read_text()
    out = {}
    for name, val in re.findall(r"\\newcommand\{\\st(\w+)\}\{(.*)\}", text):
        out[name] = latex_inline(val)
    return out


def stream_rows():
    rows = []
    for line in (PAPER / "figures/stream_table.tex").read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        if line == "\\midrule":
            rows.append(None)
            continue
        cells = [c.strip() for c in line.rstrip("\\").split("&")]
        if len(cells) != 6:
            raise SystemExit(f"unexpected table row: {line}")
        rows.append(cells)
    out, group = [], "classical"
    for r in rows:
        if r is None:
            group = "sequence"
            continue
        tds = []
        for i, c in enumerate(r):
            best = c.startswith("\\textbf{")
            c = re.sub(r"\\textbf\{(.*)\}", r"\1", c).replace("{,}", ",")
            c = latex_inline(c)
            if i == 0:
                tds.append(f'<th scope="row">{c}</th>')
            else:
                tds.append(f'<td class="{"best" if best else ""}">{c}</td>'.replace(' class=""', ""))
        out.append(f'<tr class="{group}">' + "".join(tds) + "</tr>")
    return "\n".join(out)


def pages(pdf):
    info = subprocess.run(["pdfinfo", str(pdf)], capture_output=True, text=True, check=True).stdout
    return int(re.search(r"^Pages:\s+(\d+)", info, re.M).group(1))


def render_figure(src, dst):
    """PDF -> PNG at DPI. Returns (width, height) in CSS pixels (half the bitmap)."""
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp) / "f"
        subprocess.run(["pdftocairo", "-png", "-r", str(DPI), "-singlefile", str(src), str(base)], check=True)
        shutil.copyfile(f"{base}.png", dst)
    from PIL import Image
    w, h = Image.open(dst).size
    return round(w / 2), round(h / 2)


def number_tokens(s):
    return set(re.findall(r"\d+(?:\.\d+)?", s.replace(",", "")))


def check_numbers(page):
    corpus = "".join((ROOT / p).read_text() for p in NUMBER_SOURCES).replace("{,}", ",")
    known = number_tokens(corpus)
    body = re.sub(r"<!--.*?-->", "", page, flags=re.S)
    alts = " ".join(re.findall(r'\balt="([^"]*)"', body))
    body = re.sub(r"<(script|style|pre|code|table|svg)\b.*?</\1>", "", body, flags=re.S)
    body = re.sub(r'(href|src|width|height|viewBox|d|x|y|r|cx|cy)="[^"]*"', "", body)
    body = re.sub(r"<[^>]+>", " ", body)
    body = html.unescape(body + " " + alts)
    missing = sorted(number_tokens(body) - known, key=lambda t: float(t))
    if missing:
        raise SystemExit(f"numbers on the page not found in the paper sources: {missing}")


def build(check):
    title, abstract, keywords = paper_text()
    macros = stream_macros()
    sources = {**{f"figure {k}": v for k, v in FIGURES.items()}, **{f"pdf {k}": v for k, v in PDFS.items()},
               "template": "paper/ieee/site/template.html", "text": "paper/ieee/main.tex",
               "macros": "paper/ieee/figures/stream_values.tex", "table": "paper/ieee/figures/stream_table.tex"}
    stamp = "\n".join(f"  {sha(ROOT / p)[:16]}  {p}" for p in sorted(set(sources.values())))

    figdir, pdfdir = OUT / "figures", OUT / "paper"
    dims = {}
    if check:
        from PIL import Image
        for k in FIGURES:
            w, h = Image.open(figdir / f"{k}.png").size
            dims[k] = (round(w / 2), round(h / 2))
    else:
        figdir.mkdir(parents=True, exist_ok=True)
        pdfdir.mkdir(parents=True, exist_ok=True)
        for k, src in FIGURES.items():
            dims[k] = render_figure(ROOT / src, figdir / f"{k}.png")
        for name, src in PDFS.items():
            shutil.copyfile(ROOT / src, pdfdir / name)

    page = (SITE / "template.html").read_text()
    subs = {"title": title, "abstract": abstract, "keywords": keywords, "stream_rows": stream_rows(),
            "pages_main": str(pages(ROOT / PDFS["main.pdf"])),
            "pages_supp": str(pages(ROOT / PDFS["supplementary.pdf"])), "sources": stamp,
            "repo_blob": f"{REPO}/blob/{REF}/", "clone_branch": "" if REF == "main" else f" --branch {REF}"}
    for k, (w, h) in dims.items():
        subs[f"fig:{k}"] = f'src="figures/{k}.png" width="{w}" height="{h}"'

    def fill(m):
        key = m.group(1)
        if key.startswith("st:"):
            if key[3:] not in macros:
                raise SystemExit(f"unknown streaming macro {key}")
            return macros[key[3:]]
        if key not in subs:
            raise SystemExit(f"unknown placeholder {key}")
        return subs[key]

    page = re.sub(r"\{\{([\w:]+)\}\}", fill, page)
    check_numbers(page)

    if check:
        stale = []
        if (OUT / "index.html").read_text() != page:
            stale.append("docs/index.html")
        for name, src in PDFS.items():
            if sha(pdfdir / name) != sha(ROOT / src):
                stale.append(f"docs/paper/{name}")
        if stale:
            print("stale: " + ", ".join(stale) + " (run python paper/ieee/site/build_site.py)")
            return 1
        print("docs/ is current")
        return 0
    (OUT / "index.html").write_text(page)
    (OUT / ".nojekyll").write_text("")
    print(f"wrote docs/index.html, {len(FIGURES)} figures, {len(PDFS)} PDFs")
    return 0


if __name__ == "__main__":
    sys.exit(build("--check" in sys.argv[1:]))
