"""Slide 25: the crossover chart and the window-11 relay network (author's drawings, 2026-12-05),
redrawn in the deck's palette. Numbers: 2^(L+1) and 208 = 2WH + 4H = 176 + 32 (W = 11, H = 8), as on the slide."""
import math, re
F = "Public Sans, Arial, sans-serif"
INK, TXT, MUT, RULE = '#0F1C2B', '#3A4856', '#627080', '#D5DCE3'
BLUE, BLUE2, ORANGE, SLATE = '#1D5AA6', '#5B8FCC', '#BE5A1E', '#627080'

def chart():
    W, H = 760, 196
    x0, x1, yt, yb = 64, 744, 14, 150
    X = lambda L: x0 + (L - 3) * (x1 - x0) / 5
    Y = lambda v: yb - (math.log2(v) - 4) * (yb - yt) / 5
    o = [f'<svg viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="Real multiplications per symbol against channel taps L, log scale. I/Q-factorized MLSE needs 2 to the L plus 1: 16, 32, 64, 128, 256, 512 at L = 3 to 8. The relay needs 208 at every L. The lines cross at L* = 6.70." style="max-width:100%; height:auto">']
    for v in (16, 32, 64, 128, 256, 512):
        y = Y(v); o.append(f'<line x1="{x0}" y1="{y:.1f}" x2="{x1}" y2="{y:.1f}" stroke="{RULE}" stroke-width="1"/>')
        o.append(f'<text x="{x0-8}" y="{y:.1f}" font-family="{F}" font-size="16" fill="{MUT}" text-anchor="end" dominant-baseline="central">{v}</text>')
    for L in range(3, 9):
        o.append(f'<text x="{X(L):.1f}" y="{yb+16}" font-family="{F}" font-size="16" fill="{MUT}" text-anchor="middle" dominant-baseline="central">{L}</text>')
    o.append(f'<text x="{(x0+x1)/2:.0f}" y="{yb+38}" font-family="{F}" font-size="16" fill="{TXT}" text-anchor="middle" dominant-baseline="central">Channel taps L</text>')
    ys = Y(208)
    o.append(f'<line x1="{x0}" y1="{ys:.1f}" x2="{x1}" y2="{ys:.1f}" stroke="{BLUE}" stroke-width="3"/>')
    pts = ' '.join(f'{X(L):.1f},{Y(2**(L+1)):.1f}' for L in range(3, 9))
    o.append(f'<polyline points="{pts}" fill="none" stroke="{SLATE}" stroke-width="2.5"/>')
    for L in range(3, 9):
        o.append(f'<circle cx="{X(L):.1f}" cy="{Y(2**(L+1)):.1f}" r="4.5" fill="{SLATE}" stroke="#FDFDFE" stroke-width="1.5"/>')
    Ls = math.log2(208) - 1
    xc = X(Ls)
    o.append(f'<line x1="{xc:.1f}" y1="{ys:.1f}" x2="{xc:.1f}" y2="{yb}" stroke="{ORANGE}" stroke-width="2" stroke-dasharray="5 4"/>')
    o.append(f'<circle cx="{xc:.1f}" cy="{ys:.1f}" r="7" fill="{ORANGE}" stroke="#FDFDFE" stroke-width="2"/>')
    o.append(f'<text x="{xc-12:.1f}" y="{ys-16:.1f}" font-family="{F}" font-size="17" font-weight="600" fill="{INK}" text-anchor="end" dominant-baseline="central">L* ≈ {Ls:.2f}</text>')
    # direct labels with a swatch of each mark
    o.append(f'<line x1="{x0+12}" y1="{ys-14:.1f}" x2="{x0+34}" y2="{ys-14:.1f}" stroke="{BLUE}" stroke-width="3"/>')
    o.append(f'<text x="{x0+40}" y="{ys-14:.1f}" font-family="{F}" font-size="16" fill="{TXT}" dominant-baseline="central">Relay: 208</text>')
    yl = Y(2**5.6)
    o.append(f'<line x1="{X(4.65):.1f}" y1="{yl+18:.1f}" x2="{X(4.65)+22:.1f}" y2="{yl+18:.1f}" stroke="{SLATE}" stroke-width="2.5"/>')
    o.append(f'<text x="{X(4.65)+28:.1f}" y="{yl+18:.1f}" font-family="{F}" font-size="16" fill="{TXT}" dominant-baseline="central">I/Q-factorized MLSE: 2<tspan font-size="11" dy="-7">L+1</tspan></text>')
    o.append('</svg>')
    return ''.join(o)

def network():
    W, H = 760, 196
    xi, xh, xo = 70, 400, 668
    yi = [10 + k * (158 / 21) for k in range(22)]
    yh = [16 + k * (146 / 7) for k in range(8)]
    yo = [44 + k * 30 for k in range(4)]
    o = [f'<svg viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="The window-11 relay as a network: 22 inputs, 8 hidden units, 4 outputs. The first layer takes 176 multiply-accumulates, the second 32, so 208 per symbol." style="max-width:100%; height:auto">']
    for a in yi:
        for b in yh:
            o.append(f'<line x1="{xi}" y1="{a:.1f}" x2="{xh}" y2="{b:.1f}" stroke="{BLUE2}" stroke-opacity="0.16" stroke-width="0.7"/>')
    for a in yh:
        for b in yo:
            o.append(f'<line x1="{xh}" y1="{a:.1f}" x2="{xo}" y2="{b:.1f}" stroke="{ORANGE}" stroke-opacity="0.35" stroke-width="0.9"/>')
    for a in yi: o.append(f'<circle cx="{xi}" cy="{a:.1f}" r="2.9" fill="{BLUE2}"/>')
    for a in yh: o.append(f'<circle cx="{xh}" cy="{a:.1f}" r="8" fill="{BLUE}" stroke="#FDFDFE" stroke-width="1.5"/>')
    for k, a in enumerate(yo):
        o.append(f'<circle cx="{xo}" cy="{a:.1f}" r="10" fill="{ORANGE}" stroke="#FDFDFE" stroke-width="1.5"/>')
        o.append(f'<text x="{xo+20}" y="{a:.1f}" font-family="{F}" font-size="15" fill="{TXT}" dominant-baseline="central">{k+1}</text>')
    def badge(cx, cy, label, fill):
        w = 112
        return (f'<rect x="{cx-w/2:.0f}" y="{cy-16:.0f}" width="{w}" height="32" rx="8" fill="{fill}"/>'
                f'<text x="{cx}" y="{cy}" font-family="{F}" font-size="16" font-weight="600" fill="#FFFFFF" text-anchor="middle" dominant-baseline="central">{label}</text>')
    o.append(badge(230, 89, '176 MACs', BLUE)); o.append(badge(534, 89, '32 MACs', ORANGE))
    for x, t in ((xi, '22 inputs'), (xh, '8 hidden'), (xo, '4 outputs')):
        o.append(f'<text x="{x}" y="186" font-family="{F}" font-size="15" fill="{TXT}" text-anchor="middle" dominant-baseline="central">{t}</text>')
    o.append(f'<text x="534" y="186" font-family="{F}" font-size="15" font-weight="600" fill="{INK}" text-anchor="middle" dominant-baseline="central">176 + 32 = 208</text>')
    o.append('</svg>')
    return ''.join(o)

p = 'deck/project/slides/cost.html'
h = open(p, encoding='utf-8').read()
C, N = chart(), network()
print('chart bytes', len(C), 'network bytes', len(N))
old_card = re.search(r'<div class="card blue"><p class="kicker">ARITHMETIC CROSSOVER</p><p class="num blue">L\* ≈ 6\.70 taps</p><p class="cap">(.*?)</p></div>', h).group(0)
cap = re.search(r'<p class="cap">(.*?)</p>', old_card).group(1)
new_card = (f'<div class="card blue" style="padding:14px 22px; gap:4px"><p class="kicker">ARITHMETIC CROSSOVER · L* ≈ 6.70 TAPS</p>{C}'
            f'<p class="cap" style="font-size:20px">{cap}</p></div>')
h = h.replace(old_card, new_card, 1)
tabs = [m.start() for m in re.finditer(r'<table class="t">', h)]
assert len(tabs) == 2
h = h.replace('<table class="t">', '<table class="t" style="font-size:22px">')
small = '<p class="small">Analytical counts, not runtime or hardware measurements. No latency advantage for the relay is established.</p>'
assert h.count(small) == 1
h = h.replace(small, f'<div class="card" style="padding:12px 18px; gap:0px">{N}</div>\n' + small.replace('<p class="small">', '<p class="small" style="font-size:20px">'))
open(p, 'w', encoding='utf-8').write(h)
print('ok')
