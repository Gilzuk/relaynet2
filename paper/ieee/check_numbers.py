"""Check that every number in the paper body appears in its sources.

Sources: the thesis chapters (thesis/chapters/*.tex) and the DFE study's generated
tables and values (supplementary/dfe_study/paper/*.tex). Prints the numbers that
appear in neither; each of those must be explained by hand (layout widths, or a
difference computed from tabulated values). Run from the repository root:

    python paper/ieee/check_numbers.py
"""
import glob
import re

paper = open('paper/ieee/main.tex').read()
paper = '\n'.join(l for l in paper.split('\n') if not l.lstrip().startswith('%'))
thesis = ''.join(open(f).read() for f in sorted(glob.glob('thesis/chapters/*.tex'))
                 if '/_' not in f)
dfe = ''.join(open(f).read() for f in sorted(glob.glob('supplementary/dfe_study/paper/*.tex')))


def norm(t):
    return t.replace('{,}', ',').replace('\\,', '')


sources = {'thesis': norm(thesis), 'dfe-data': norm(dfe)}
found = {}
for n in re.findall(r'(?<![\w.\\])(\d[\d,]*\.?\d*)', paper):
    n = n.rstrip('.,')
    if n and n not in found:
        found[n] = None
trivial = re.compile(r'^(\d|1\d|20|0\.\d)$')  # single digits, 10-20, one decimal
missing = []
for n in found:
    if trivial.match(n):
        continue
    pat = re.compile(r'(?<![\d.])' + re.escape(n) + r'(?![\d])')
    if not any(pat.search(s) for s in sources.values()):
        missing.append(n)
print(f'{len(found)} distinct numbers; {len(missing)} not found verbatim in the sources:')
print(' '.join(missing) if missing else '(none)')
