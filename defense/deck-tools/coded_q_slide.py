"""Builds deck/project/slides/b-coded-questions.html: the matched-metric examiner-questions slide."""
import html, sys
sys.path.insert(0, '.')
from coded_q_notes import text as NOTES

BASE = "https://cdn.jsdelivr.net/gh/Gilzuk/relaynet2-thesis@020c04a42fd1f05ee2c52b9317c09af39cfc3ef2/defense-excerpts/"
LINK = 'style="color:inherit; text-decoration:underline; text-decoration-color:rgba(29,90,166,0.5); text-underline-offset:3px"'
HE_CLAIM = "⁧שאלות אפשריות של הבוחנים על המטריקה המותאמת ועל הוגנות ההשוואה⁩"

LEFT = ("THE METRIC AND THE FIX", [
    ("1 · Why does zero-forcing change the noise?", "ỹ = y/h = x + n/h has variance 1/(2γ|h|²) per axis, so faded symbols are noisier."),
    ("2 · What changed in the metric?", "|ỹ − x|² became |h|²·|ỹ − x|² = |y − hx|²: reliable symbols count more."),
    ("3 · Only at the destination?", "No. Relay Viterbi |h₁|², soft-relay BCJR 1/(2γ|h₁|²), destination |h₂|²; AF uses both hops."),
    ("4 · Were the networks retrained?", "No. The same 756-parameter MLP weights; only the destination metric changed."),
])
RIGHT = ("RESULT AND FAIRNESS", [
    ("5 · Hard vs soft read-out?", "One network: the most probable point s, or the mean Σ pₖsₖ over the 4 QPSK points."),
    ("6 · How large is the gap at 20 dB?", "3 vs 2,667 bit errors in 3 × 10⁶ bits: 1.0 × 10⁻⁶ vs 8.89 × 10⁻⁴, 889× lower."),
    ("7 · Is the comparison fair?", "Asymmetric: the decoder uses |h₁|², the MLP gets no gain. An MLP given reliability is future work."),
    ("8 · Why doesn't |h₂|² weighting help the MLP?", "It models hop 2 only, not relay errors. An interpretation; the mechanism was not isolated."),
])
Q9 = ("9 · IS CODED MAMBA THEREFORE INFERIOR?", "Not shown: the coded Mamba relay was not rerun with matched metrics.")

def card(cls, kicker, qs):
    items = ''.join(
        f'<div style="display:flex; flex-direction:column; gap:2px"><h3 style="font-size:25px">{html.escape(q)}</h3>'
        f'<p class="cap" style="font-size:23px">{html.escape(a)}</p></div>' for q, a in qs)
    return f'<div class="card{cls}" style="flex:1; gap:12px; padding:24px 30px"><p class="kicker">{kicker}</p>{items}</div>'

aside = html.escape(NOTES, quote=False).replace('\n', '<br>')
out = f'''<section id="b-coded-questions">
<div class="head"><p class="eyebrow">BACKUP · CODED FORWARDING</p><h2>Matched metrics: likely examiner questions</h2>
<p class="he-claim" dir="rtl" lang="he" style="font-family:'Frank Ruhl Libre', serif; font-weight:500; line-height:1.25; margin:0; text-align:right; direction:rtl; unicode-bidi:isolate; font-size:34px; color:var(--text)">{HE_CLAIM}</p></div>
<div class="row tight">
{card('', *LEFT)}
{card(' blue', *RIGHT)}
</div>
<div class="card orange" style="gap:4px; padding:20px 30px"><p class="kicker">{Q9[0]}</p><p class="cap" style="font-size:23px">{html.escape(Q9[1])}</p></div>
<div class="foot"><p><a href="{BASE}p068.pdf" {LINK}>§5.5.1</a>, <a href="{BASE}p069.pdf" {LINK}>Table 5.4</a> · Thesis pp. 55–57 · Backup slide for the coded study</p><p class="pg"></p></div>
<aside>{aside}</aside>
</section>
'''
open(sys.argv[1] if len(sys.argv) > 1 else "deck/project/slides/b-coded-questions.html", "w").write(out)
print('written', len(out), 'bytes; notes', len(NOTES), 'chars')
