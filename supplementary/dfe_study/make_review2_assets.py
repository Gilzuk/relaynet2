"""Tables, figures and in-text numbers for the second-round review checks, as quoted by the IEEE paper.

Reads only committed outputs of review_checks_2.py:
    review_checks_2_part_e.csv, review_checks_2_part_t.csv, review_checks_2_part_g.csv,
    review_checks_2_summary.json
Every statistic is read from the summary, apart from block means and sorted block BERs for the figures,
which are recomputed from the CSVs exactly as review_checks_2.bm computes them. The Walsh-Hadamard
coefficients of Corollary 1 are computed here from the amplifier law (no data).
Writes into paper/:
    review2_values.tex        \\rb... macros
    tab_review2_tests.tex     the fifteen pre-specified tests E1-E3, S1-S4, G1a-G4b
    tab_review2_ablation.tex  MLP-IQ -> PC-MLP -> PC-MLP + feedback, one change per step
    tab_review2_tail.tex      block-BER tail metrics at fixed effective SNR, A = 0.45 and 0.7
    tab_review2_ood.tex       unseen channel families G1-G4
    fig_review2_seeds.pdf     per-seed difference PC-MLP + feedback - LS DFE (20 training seeds)
    fig_review2_tail.pdf      CDF, CCDF and block scatter, retrained MLP against nonlinear DFE

    python make_review2_assets.py
"""
import itertools
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

O = Path(__file__).resolve().parent
OUT = O / 'paper'
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                     'font.family': 'DejaVu Serif', 'pdf.fonttype': 42})
SAVE = dict(metadata={'CreationDate': None, 'ModDate': None})
COL = {'learned': '#9B7040', 'family': '#1B4D79', 'oracle': '#167D79', 'grey': '#8A8A8A'}


def f5(x):
    return f'{x:.5f}'


def sgn5(x):
    return f'{x:+.5f}'.replace('-', '$-$').replace('+', '$+$')


def pfmt(p):
    if p < 1e-300:                      # below double precision: the t distribution's tail underflows
        return r'$<10^{-300}$'
    if p >= .001:
        return f'{p:.3f}'
    m, e = f'{p:.1e}'.split('e')
    return f'${m}\\times10^{{{int(e)}}}$'


def bm(df, method, seeds=None):
    g = df[df.method == method]
    if seeds is not None:
        g = g[g.seed.isin(seeds)]
    return (g.errors / g.bits).groupby(g.block).mean()


def walsh(h, A):
    """Coefficients c_S of Corollary 1 for taps h (normalized here) and Rapp parameter A."""
    h = np.asarray(h, float); h = h / np.linalg.norm(h); n = len(h) - 1
    g = lambda t: t / np.sqrt(1 + (t / A) ** 2)
    pats = list(itertools.product([1., -1.], repeat=n))
    tau = {p: .5 * (g(np.dot(h[1:], p) + h[0]) + g(np.dot(h[1:], p) - h[0])) for p in pats}
    return {S: float(np.mean([tau[p] * np.prod([p[i] for i in S]) for p in pats]))
            for r in range(n + 1) for S in itertools.combinations(range(n), r)}


def main():
    res = json.loads((O / 'review_checks_2_summary.json').read_text())
    E = pd.read_csv(O / 'review_checks_2_part_e.csv')
    T = pd.read_csv(O / 'review_checks_2_part_t.csv')
    tests = res['tests']; v = {}
    v['rbBlocksE'] = f"{E.block.nunique():,}"; v['rbBlocksT'] = f"{T.block.nunique():,}"
    G = pd.read_csv(O / 'review_checks_2_part_g.csv'); v['rbBlocksG'] = str(G.block.nunique())
    v['rbDelta'] = r'5\times10^{-4}'
    assert abs(res['delta'] - 5e-4) < 1e-15

    # ------------------------------------------------ Part E: levels
    pe = res['part_e']
    for key, meth in [('rbLs', 'LS DFE'), ('rbFb', 'PC-MLP + feedback'), ('rbNl', 'Nonlinear DFE, exact taps, blind phase'),
                      ('rbFixed', 'Fixed DFE (0.3, 0.2)'), ('rbAnalytic', 'Analytic DFE'), ('rbMlp', 'MLP-IQ'),
                      ('rbPc', 'PC-MLP'), ('rbIdeal', 'Ideal relay')]:
        v[key] = f5(pe[meth]['destination']['mean'])
    v['rbFbRelay'] = f5(pe['PC-MLP + feedback']['relay']['mean']); v['rbLsRelay'] = f5(pe['LS DFE']['relay']['mean'])
    v['rbNlRelay'] = f5(pe['Nonlinear DFE, exact taps, blind phase']['relay']['mean'])

    # ------------------------------------------------ Part E: training seeds
    ps = res['per_seed']; e1 = tests['E1']
    neg = [p for p in ps if p['diff']['high'] < 0]; pos = [p for p in ps if p['diff']['low'] > 0]
    v['rbSeeds'] = str(len(ps)); v['rbSeedsNeg'] = str(len(neg)); v['rbSeedsPos'] = str(len(pos))
    v['rbSeedsUnres'] = str(len(ps) - len(neg) - len(pos))
    v['rbSeedsPosList'] = ', '.join(str(p['seed']) for p in pos)
    v['rbSeedsUnresList'] = ' and '.join(str(p['seed']) for p in ps if p not in neg and p not in pos)
    v['rbSeedMean'], v['rbSeedLo'], v['rbSeedHi'] = sgn5(e1['mean']), sgn5(e1['low']), sgn5(e1['high'])
    v['rbSeedP'] = pfmt(e1['p_holm'])
    d = [p['diff']['mean'] for p in ps]
    v['rbSeedDiffMin'], v['rbSeedDiffMax'] = sgn5(min(d)), sgn5(max(d))
    v['rbLsSeedLo'], v['rbLsSeedHi'] = f5(min(p['ls'] for p in ps)), f5(max(p['ls'] for p in ps))
    v['rbFbSeedLo'], v['rbFbSeedHi'] = f5(min(p['fb'] for p in ps)), f5(max(p['fb'] for p in ps))
    # Relative reduction of the 20-seed mean (LS DFE -> PC-MLP + feedback) and seeds with a negative point estimate.
    ls20, fb20 = pe['LS DFE']['destination']['mean'], pe['PC-MLP + feedback']['destination']['mean']
    v['rbSeedRel'] = f"{100 * (ls20 - fb20) / ls20:.1f}"
    v['rbSeedsNegPoint'] = str(sum(x < 0 for x in d))
    de = res['descriptive_e']
    v['rbFbLs'], v['rbFbLsLo'], v['rbFbLsHi'] = (sgn5(de['fb20_minus_ls20'][k]) for k in ('mean', 'low', 'high'))
    v['rbFbLsThree'] = sgn5(de['fb3_minus_ls3']['mean'])
    first3 = {p['seed']: p for p in ps if p['seed'] in (11, 22, 33)}
    v['rbPairThreeMin'] = f5(min(abs(p['diff']['mean']) for p in first3.values()))
    v['rbPairThreeMax'] = f5(max(abs(p['diff']['mean']) for p in first3.values()))
    assert all(p['diff']['high'] < 0 for p in first3.values())

    # ------------------------------------------------ Part E: equivalence
    for key, t in [('rbEtwo', 'E2'), ('rbEthree', 'E3')]:
        e = tests[t]
        v[key] = sgn5(e['mean']); v[key + 'Lo'] = sgn5(e['ci90_low']); v[key + 'Hi'] = sgn5(e['ci90_high'])
        v[key + 'CiLo'] = sgn5(e['low']); v[key + 'CiHi'] = sgn5(e['high']); v[key + 'P'] = pfmt(e['p_holm'])

    # ------------------------------------------------ ablation
    ab = res['ablation']; lv = ab['levels']
    names = list(lv)
    labels = {'MLP-IQ': ('MLP-IQ', 'raw I/Q (22)', '7', 'yes', 'bit', '--'),
              'AB1 MLP-IQ-14': ('AB1', 'raw I/Q (22)', '14', 'yes', 'bit', 'hidden units'),
              'AB2 PC input, bit target': ('AB2', 'phase-comp.\\ (11)', '14', 'yes', 'bit', 'blind phase'),
              'AB3 PC input, symbol target': ('AB3', 'phase-comp.\\ (11)', '14', 'yes', 'symbol', 'target, diff.\\ dec.'),
              'PC-MLP': ('PC-MLP', 'phase-comp.\\ (11)', '14', 'no', 'symbol', 'no biases'),
              'PC-MLP + feedback (seeds 11/22/33)': ('+ FB', 'phase-comp.\\ (11) + 2 FB', '12', 'no', 'symbol',
                                                     'decision feedback')}
    L = [r'\begin{tabular}{@{}l l c c c l r r@{}}\toprule',
         r'Step & Input & Units & Biases & Target & Change & BER & Step change [95\% interval]\\\midrule']
    for i, k in enumerate(names):
        a, inp, hu, bias, tgt, ch = labels[k]
        step = '' if i == 0 else (lambda s: f"{sgn5(s['mean'])} [{sgn5(s['low'])}, {sgn5(s['high'])}]")(
            ab['steps'][f'{k} - {names[i - 1]}'])
        L.append(f"{a} & {inp} & {hu} & {bias} & {tgt} & {ch} & {f5(lv[k]['mean'])} & {step}\\\\")
    L.append(r'\midrule LS DFE & phase-comp.\ (11) + 2 FB & -- & -- & symbol & least squares & '
             f"{f5(ab['ls_dfe_seeds3']['mean'])} & \\\\")
    L.append(r'\bottomrule\end{tabular}')
    (OUT / 'tab_review2_ablation.tex').write_text('\n'.join(L) + '\n')
    st = ab['steps']; keys = list(st)
    v['rbAbCap'], v['rbAbPhase'], v['rbAbSym'], v['rbAbBias'], v['rbAbFb'] = (sgn5(st[k]['mean']) for k in keys)
    v['rbAbPhaseLo'], v['rbAbPhaseHi'] = sgn5(st[keys[1]]['low']), sgn5(st[keys[1]]['high'])
    tot = lv['PC-MLP']['mean'] - lv['MLP-IQ']['mean']; v['rbAbTotal'] = sgn5(tot)
    v['rbAbPhaseShare'] = f"{100 * st[keys[1]]['mean'] / tot:.0f}"
    v['rbAbLsThree'] = f5(ab['ls_dfe_seeds3']['mean']); v['rbAbFbThree'] = f5(lv[names[-1]]['mean'])
    v['rbAbTwo'] = f5(lv['AB2 PC input, bit target']['mean'])
    v['rbAbRecovered'] = f"{100 * (lv['MLP-IQ']['mean'] - lv['PC-MLP']['mean']) / (lv['MLP-IQ']['mean'] - ab['ls_dfe_seeds3']['mean']):.0f}"

    # ------------------------------------------------ Part T: tail
    pt = res['part_t']
    det = [('MLP retrained hard', 'MLP'), ('Nonlinear DFE midpoint', 'NL DFE')]
    L = [r'\begin{tabular}{@{}l l r r r r r r r r@{}}\toprule',
         r'$A$ & & Mean & Median & 95\% & 99\% & CVaR$_{10}$ & $P_{\mathrm{out}}(0.05)$ & '
         r'$P_{\mathrm{out}}(0.1)$ & Lower in\\\midrule']
    for A, e in pt.items():
        won = {'MLP retrained hard': e['blocks_mlp_lower'], 'Nonlinear DFE midpoint': e['blocks_nl_lower']}
        for j, (k, lab) in enumerate(det):
            mm = e['metrics'][k]
            L.append((f"{A}" if j == 0 else '') + f" & {lab} & " + ' & '.join(f5(mm[q]) for q in
                     ('mean', 'median', 'p95', 'p99', 'cvar10')) + f" & {mm['outage05']:.3f} & {mm['outage10']:.3f} & "
                     + str(won[k]) + r'\\')
        if A != list(pt)[-1]:
            L.append(r'\midrule')
    L.append(r'\bottomrule\end{tabular}')
    (OUT / 'tab_review2_tail.tex').write_text('\n'.join(L) + '\n')
    for A, tag in [('0.45', 'A'), ('0.7', 'B')]:
        e = pt[A]; mm = e['metrics']
        for k, dk in [('MLP retrained hard', 'Mlp'), ('Nonlinear DFE midpoint', 'Nl'), ('DFE damped', 'Fixed')]:
            for q, qk in [('mean', 'Mean'), ('median', 'Med'), ('p99', 'Pnn'), ('cvar10', 'Cvar'), ('p90', 'Pninety')]:
                v[f'rbT{tag}{dk}{qk}'] = f5(mm[k][q])
            v[f'rbT{tag}{dk}OutFive'] = f"{mm[k]['outage05']:.3f}"; v[f'rbT{tag}{dk}OutTen'] = f"{mm[k]['outage10']:.3f}"
        v[f'rbT{tag}MlpWins'] = str(e['blocks_mlp_lower']); v[f'rbT{tag}NlWins'] = str(e['blocks_nl_lower'])
        v[f'rbT{tag}Ties'] = str(e['ties'])
        v[f'rbT{tag}MlpWinPct'] = f"{100 * e['blocks_mlp_lower'] / sum((e['blocks_mlp_lower'], e['blocks_nl_lower'], e['ties'])):.0f}"
        d_ = e['mlp_minus_nl']; v[f'rbT{tag}Diff'], v[f'rbT{tag}DiffLo'], v[f'rbT{tag}DiffHi'] = (sgn5(d_[q]) for q in ('mean', 'low', 'high'))
        v[f'rbT{tag}Nominal'] = f"{e['nominal_snr']:.2f}"
    for t in ('S1', 'S2', 'S3', 'S4'):
        v[f'rb{t[0]}{"ABCD"[int(t[1]) - 1]}P'] = pfmt(tests[t]['p_holm'])
    v['rbSCvar'], v['rbSCvarLo'], v['rbSCvarHi'] = (sgn5(tests['S3'][q]) for q in ('mean', 'low', 'high'))
    v['rbSOutMlpOnly'], v['rbSOutNlOnly'] = str(tests['S4']['mlp_only']), str(tests['S4']['nl_only'])

    # ------------------------------------------------ Part G
    pg = res['part_g']
    cols = [('MLP-IQ', 'MLP-IQ', 'learned'), ('PC-MLP', 'PC-MLP', 'learned'), ('Fixed DFE (0.3, 0.2)', 'Fixed', 'family'),
            ('Analytic DFE', 'Analytic', 'family'), ('LS DFE', 'LS DFE', 'family'),
            ('PC-MLP + feedback', 'PC-MLP+FB', 'learned'), ('Nonlinear DFE, exact taps, blind phase', 'NL exact', 'oracle'),
            ('Ideal relay', 'Ideal', 'ref')]
    L = [r'\begin{tabular}{@{}l ' + 'r' * len(cols) + r' r r@{}}\toprule',
         r'Family & ' + ' & '.join(c[1] for c in cols) + r' & FB $-$ LS & Fixed $-$ MLP-IQ\\\midrule']
    fam_label = {'G1': r'G1 stronger ISI', 'G2': r'G2 negative $h_2$', 'G3': r'G3 four taps', 'G4': r'G4 $A=0.8$'}
    nbest = min(pe[c[0]]['destination']['mean'] for c in cols if c[2] not in ('oracle', 'ref'))
    bold = lambda x, c: r'\textbf{' + f5(x) + '}' if (c[2] not in ('oracle', 'ref') and x == nbest) else f5(x)
    L.insert(2, r'Nominal & ' + ' & '.join(bold(pe[c[0]]['destination']['mean'], c) for c in cols)
             + f" & {sgn5(res['descriptive_e']['fb20_minus_ls20']['mean'])} & "
             + f"{sgn5(res['descriptive_e']['fixed_minus_mlp']['mean'])}" + r'\\\midrule')
    for gk, e in pg.items():
        best = min(e['ber'][c[0]]['mean'] for c in cols if c[2] != 'oracle' and c[2] != 'ref')
        cells = []
        for c in cols:
            x = e['ber'][c[0]]['mean']; s = f5(x)
            cells.append(r'\textbf{' + s + '}' if (c[2] not in ('oracle', 'ref') and x == best) else s)
        ta, tb = tests[f'{gk}a'], tests[f'{gk}b']
        star = lambda t: '$^{*}$' if t['supported'] else ''
        L.append(f"{fam_label[gk]} & " + ' & '.join(cells) + f" & {sgn5(ta['mean'])}{star(ta)} & {sgn5(tb['mean'])}{star(tb)}" + r'\\')
    L.append(r'\bottomrule\end{tabular}')
    (OUT / 'tab_review2_ood.tex').write_text('\n'.join(L) + '\n')
    for gk, e in pg.items():
        tag = {'G1': 'One', 'G2': 'Two', 'G3': 'Three', 'G4': 'Four'}[gk]
        for c, ck in [('MLP-IQ', 'Mlp'), ('PC-MLP', 'Pc'), ('Fixed DFE (0.3, 0.2)', 'Fixed'), ('Analytic DFE', 'Analytic'),
                      ('LS DFE', 'Ls'), ('PC-MLP + feedback', 'Fb'), ('Nonlinear DFE, exact taps, blind phase', 'Nl'),
                      ('Ideal relay', 'Ideal')]:
            v[f'rbG{tag}{ck}'] = f5(e['ber'][c]['mean'])
        v[f'rbG{tag}FbSeeds'] = str(e['fb_seeds_lower'])
        for t, tk in [('a', 'FbLs'), ('b', 'FixMlp')]:
            tt = tests[f'{gk}{t}']
            v[f'rbG{tag}{tk}'], v[f'rbG{tag}{tk}Lo'], v[f'rbG{tag}{tk}Hi'] = (sgn5(tt[q]) for q in ('mean', 'low', 'high'))
            v[f'rbG{tag}{tk}P'] = pfmt(tt['p_holm'])
        v[f'rbG{tag}AnaFix'] = sgn5(e['analytic_minus_fixed']['mean'])
        v[f'rbG{tag}FbNl'] = sgn5(e['fb_minus_nl_exact']['mean'])

    # ------------------------------------------------ tests table
    hyp = {'E1': r'PC-MLP + FB $-$ LS DFE $<0$, over 20 seeds',
           'E2': r'$|$PC-MLP + FB $-$ NL DFE, exact taps$|<\delta$',
           'E3': r'$|$analytic DFE $-$ fixed DFE$|<\delta$',
           'S1': r'$A=0.45$: MLP $-$ NL DFE $<0$ (mean)',
           'S2': r'$A=0.45$: NL DFE lower in most blocks',
           'S3': r'$A=0.45$: CVaR$_{10}$, MLP $-$ NL DFE $<0$',
           'S4': r'$A=0.45$: $P_{\mathrm{out}}(0.1)$, MLP $-$ NL DFE $<0$'}
    for gk in pg:
        hyp[f'{gk}a'] = f'{gk}: PC-MLP + FB $-$ LS DFE $\\neq0$'
        hyp[f'{gk}b'] = f'{gk}: fixed DFE $-$ MLP-IQ $\\neq0$'
    L = [r'\begin{tabular}{@{}l l r c c c@{}}\toprule',
         r' & Hypothesis & Estimate & Interval & Holm $p$ & Outcome\\\midrule']
    for k in hyp:
        e = tests[k]
        if k in ('E2', 'E3'):
            iv = f"[{sgn5(e['ci90_low'])}, {sgn5(e['ci90_high'])}]$^\\dagger$"
            out = 'equivalent' if e['supported'] else 'not shown'
        elif 'low' in e:
            iv = f"[{sgn5(e['low'])}, {sgn5(e['high'])}]"; out = 'supported' if e['supported'] else 'not supported'
        else:
            iv = ''; out = 'supported' if e['supported'] else 'not supported'
        est = (f"{e['nl_lower']}/{e['n']}" if k == 'S2' else sgn5(e['mean']))
        L.append(f"{k} & {hyp[k]} & {est} & {iv} & {pfmt(e['p_holm'])} & {out}\\\\")
    L.append(r'\bottomrule\end{tabular}')
    (OUT / 'tab_review2_tests.tex').write_text('\n'.join(L) + '\n')
    v['rbNSupported'] = str(sum(e['supported'] for e in tests.values()))

    # ------------------------------------------------ Corollary 1: Walsh-Hadamard coefficients
    mid4 = (1, .5, .35, .2)
    c12 = walsh(mid4, 1.2); c08 = walsh(mid4, .8); cinf = walsh(mid4, 1e12)
    assert max(abs(c) for S, c in c12.items() if len(S) % 2 == 0) < 1e-12           # even terms vanish
    assert max(abs(c) for S, c in cinf.items() if len(S) == 3) < 1e-9                # linear channel: no cubic term
    c3 = walsh((1, .5, .35), 1.2)
    assert max(abs(c) for S, c in c3.items() if len(S) != 1) < 1e-12                  # Proposition 1
    lin = min(c for S, c in c12.items() if len(S) == 1)
    v['rbCubicMid'] = f"{c12[(0, 1, 2)]:.4f}"; v['rbCubicStrong'] = f"{c08[(0, 1, 2)]:.4f}"
    v['rbCubicRel'] = f"{100 * c12[(0, 1, 2)] / lin:.1f}"

    # ------------------------------------------------ figure: training seeds
    fig, ax = plt.subplots(figsize=(3.45, 1.9))
    order = sorted(ps, key=lambda p: p['diff']['mean'])
    for i, p in enumerate(order):
        dd = p['diff']; c = COL['family'] if dd['high'] < 0 else (COL['learned'] if dd['low'] > 0 else COL['grey'])
        ax.plot([i, i], [dd['low'], dd['high']], color=c, lw=1.4)
        ax.plot(i, dd['mean'], 'o', ms=3.2, color=c)
    ax.axhline(0, color='#333333', lw=.7)
    ax.axhline(e1['mean'], color=COL['family'], lw=.8, ls='--')
    ax.set_xticks(range(len(order))); ax.set_xticklabels([str(p['seed']) for p in order], rotation=90, fontsize=6)
    ax.set_xlabel('Training seed (sorted)', fontsize=7.5)
    ax.set_ylabel('BER difference,\nPC-MLP + FB $-$ LS DFE', fontsize=7.5); ax.tick_params(axis='y', labelsize=7)
    ax.grid(True, axis='y', alpha=.25)
    fig.savefig(OUT / 'fig_review2_seeds.pdf', bbox_inches='tight', pad_inches=.02, **SAVE); plt.close(fig)

    # ------------------------------------------------ figure: tail at A = 0.45 (and 0.7 dashed)
    fig, axs = plt.subplots(1, 3, figsize=(7.16, 2.15))
    for A, ls in [(0.45, '-'), (0.7, '--')]:
        g = T[np.isclose(T.saturation, A)]
        for meth, lab, c in [('MLP retrained hard', 'retrained MLP', COL['learned']),
                             ('Nonlinear DFE midpoint', 'nonlinear DFE', COL['family'])]:
            x = np.sort(bm(g, meth).values); F = np.arange(1, len(x) + 1) / len(x)
            axs[0].step(x, F, where='post', color=c, ls=ls, lw=1.1, label=f'{lab}, $A={A:g}$')
            axs[1].step(x, 1 - F + 1 / len(x), where='post', color=c, ls=ls, lw=1.1)
    axs[0].set_xlim(0, .1); axs[0].set_xlabel('Block BER', fontsize=7.5); axs[0].set_ylabel('CDF', fontsize=7.5)
    axs[0].legend(fontsize=5.8, frameon=False, loc='lower right', bbox_to_anchor=(1.02, .02), handlelength=1.6)
    axs[1].set_yscale('log'); axs[1].set_xlim(0, .3); axs[1].set_ylim(1e-3, 1.1)
    for eps in (.05, .1):
        axs[1].axvline(eps, color=COL['grey'], lw=.6, ls=':')
    axs[1].set_xlabel(r'Block BER $\varepsilon$', fontsize=7.5); axs[1].set_ylabel(r'$\Pr\{\mathrm{BER}\geq\varepsilon\}$', fontsize=7.5)
    g = T[np.isclose(T.saturation, .45)]
    a_ = bm(g, 'Nonlinear DFE midpoint'); b_ = bm(g, 'MLP retrained hard').reindex(a_.index)
    axs[2].loglog(a_.values, b_.values, '.', ms=2.2, color=COL['learned'], alpha=.6, rasterized=True)
    lo, hi = .015, .35
    axs[2].plot([lo, hi], [lo, hi], color='#333333', lw=.7)
    axs[2].set_xlim(lo, hi); axs[2].set_ylim(lo, hi)
    from matplotlib.ticker import NullFormatter
    for ax_ in (axs[2].xaxis, axs[2].yaxis):
        ax_.set_minor_formatter(NullFormatter())
    tk = [.02, .05, .1, .2]
    axs[2].set_xticks(tk); axs[2].set_xticklabels([f'{t:g}' for t in tk])
    axs[2].set_yticks(tk); axs[2].set_yticklabels([f'{t:g}' for t in tk])
    axs[2].set_xlabel('Nonlinear DFE, block BER', fontsize=7.5); axs[2].set_ylabel('Retrained MLP, block BER', fontsize=7.5)
    axs[2].text(.03, .95, f"MLP lower in {pt['0.45']['blocks_mlp_lower']} of {len(a_)}", transform=axs[2].transAxes,
                fontsize=6.5, va='top')
    for ax, t in zip(axs, ('(a)', '(b)', '(c) $A=0.45$')):
        ax.tick_params(labelsize=7); ax.grid(True, alpha=.25); ax.set_title(t, fontsize=8)
    fig.tight_layout(w_pad=1.2)
    fig.savefig(OUT / 'fig_review2_tail.pdf', bbox_inches='tight', pad_inches=.02, dpi=300, **SAVE); plt.close(fig)

    # ------------------------------------------------ macros
    assert all(not any(ch.isdigit() for ch in k) for k in v), [k for k in v if any(ch.isdigit() for ch in k)]
    (OUT / 'review2_values.tex').write_text(
        '% Generated by make_review2_assets.py from review_checks_2 outputs; do not hand-edit.\n'
        + ''.join(f'\\newcommand{{\\{k}}}{{{val}}}\n' for k, val in sorted(v.items())))
    print(f'{len(v)} macros; tables and figures written')


if __name__ == '__main__':
    main()
