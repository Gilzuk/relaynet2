"""Check that every number in the paper body appears in its sources.

Sources: the thesis chapters as they stand on the repository's main branch
(git show <ref>:thesis/chapters/*.tex, default ref origin/main), which is the
authoritative thesis text, and the DFE study's generated tables and values
(supplementary/dfe_study/paper/*.tex) in the working tree. Prints the numbers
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


sources = {'thesis': norm(thesis), 'dfe-data': norm(dfe)}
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
        if not any(pat.search(s) for s in sources.values()):
            missing.append(n)
    print(f'{doc}: {len(found)} distinct numbers; {len(missing)} not found verbatim in the sources:')
    print(' '.join(missing) if missing else '(none)')
