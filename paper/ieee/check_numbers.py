"""Check that every number in the paper body appears in its sources.

Sources: the thesis chapters as they stand on the repository's main branch
(git show <ref>:thesis/chapters/*.tex, default ref origin/main), which is the
authoritative thesis text, and the DFE study's generated tables and values
(supplementary/dfe_study/paper/*.tex) in the working tree, the rows and macros of the
second implementation, its 200-run follow-ups and the secondary analyses
(supplementary/dfe_study/transfer/*.tex, transfer200/*.tex, paper/ieee/figures/*.tex), and the
summary CSVs of transfer/ and transfer200/ up to the paper's rounding
(numbers with three or more decimals). Prints the numbers
that appear in neither; each of those must be explained by hand (layout widths,
or a value computed from tabulated ones; see README.md). Run from the
repository root after `git fetch origin main`:

    python paper/ieee/check_numbers.py [ref [file ...]]
"""
import glob
import re
import subprocess
import sys

ref = sys.argv[1] if len(sys.argv) > 1 else 'origin/main'


def git(*args):
    return subprocess.run(['git', *args], check=True, capture_output=True,
                          text=True).stdout


commit = git('rev-parse', '--short', ref).strip()
names = [p for p in git('ls-tree', '--name-only', f'{ref}:thesis/chapters').split()
         if p.endswith('.tex') and not p.startswith('_')]
thesis = ''.join(git('show', f'{ref}:thesis/chapters/{p}') for p in sorted(names))

docs = sys.argv[2:] or ['paper/ieee/main.tex', 'paper/ieee/supplementary.tex']
dfe = ''.join(open(f).read() for f in sorted(glob.glob('supplementary/dfe_study/paper/*.tex')))


def norm(t):
    return t.replace('{,}', ',').replace('\\,', '')


# The second implementation (transfer, memory, mobility, tracking) and the secondary analyses:
# generated rows and macros verbatim, and summary CSVs up to the paper's rounding.
gen = (sorted(glob.glob('supplementary/dfe_study/transfer/*.tex')) + sorted(glob.glob('supplementary/dfe_study/transfer200/*.tex'))
       + sorted(glob.glob('paper/ieee/figures/*.tex')))
transfer = ''.join(open(f).read() for f in gen if not f.endswith('figure_values.tex'))
csv_floats = []
for f in sorted(glob.glob('supplementary/dfe_study/transfer/*.csv')) + sorted(glob.glob('supplementary/dfe_study/transfer200/*.csv')):
    csv_floats += [float(x) for x in re.findall(r'(?<![\w.])-?\d+\.\d+(?:e-?\d+)?', open(f).read())]

sources = {'thesis': norm(thesis), 'dfe-data': norm(dfe), 'transfer': norm(transfer)}


def rounded_csv(n):
    """True if some summary-CSV value rounds to n at n's number of decimals (three or more)."""
    if '.' not in n or len(n.split('.')[1]) < 3:
        return False
    d = len(n.split('.')[1]); v = float(n.replace(',', ''))
    return any(round(abs(x), d) == v for x in csv_floats)
trivial = re.compile(r'^(\d|1\d|20|0\.\d)$')  # single digits, 10-20, one decimal
print(f'thesis: {ref} ({commit}), {len(names)} chapter files')
for doc in docs:
    paper = open(doc).read()
    paper = '\n'.join(l for l in paper.split('\n') if not l.lstrip().startswith('%'))
    found = {}
    for n in re.findall(r'(?<![\w.\\])(\d[\d,]*\.?\d*)', paper):
        n = n.rstrip('.,')
        if n and n not in found:
            found[n] = None
    missing = []
    for n in found:
        if trivial.match(n):
            continue
        pat = re.compile(r'(?<![\d.])' + re.escape(n) + r'(?![\d])')
        if not any(pat.search(s) for s in sources.values()) and not rounded_csv(n):
            missing.append(n)
    print(f'{doc}: {len(found)} distinct numbers; {len(missing)} not found verbatim in the sources:')
    print(' '.join(missing) if missing else '(none)')
