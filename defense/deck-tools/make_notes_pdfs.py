#!/usr/bin/env python3
"""Speaker notes as two reading files, one per language: speaker_notes_he.html (Hebrew only, right to
left) and speaker_notes_en.html (English only, left to right), printed to PDF by the caller. One page per
slide: slide number, title, a thumbnail of the slide and that slide's notes, as they stand in the deck.

  python3 make_notes_pdfs.py DECK_DIR RENDER_DIR OUT_DIR [KATEX_JS]

DECK_DIR holds project/deck.json and project/slides/*.html; RENDER_DIR holds png/<id>.png (1920x1080)
and fonts/all.css. The notes come from <aside>, line breaks at <br>, split into the Hebrew lines and the
English section (from an ENGLISH: marker, an 'English' heading, or the first line of English prose).
Formula lines stay in the section they sit in, and a \\[ ... \\] block stays together. With KATEX_JS
(katex.min.js 0.16.9) the formulas are rendered as MathML; without it they stay as LaTeX text.
"""
import html, json, os, re, subprocess, sys

DECK, RENDER, OUT = sys.argv[1:4]
KATEX = sys.argv[4] if len(sys.argv) > 4 else ''
BS = '\\'
is_he = lambda t: any('\u0590' <= c <= '\u05ff' for c in t)
TEX_CMD = re.compile(r'\\[A-Za-z]+')


def notes_lines(h):
    m = re.search(r'<aside>([\s\S]*?)</aside>', h)
    if not m:
        return []
    out = []
    for l in m.group(1).split('<br>'):
        t = html.unescape(re.sub(r'<[^>]+>', '', l)).replace('\u00a0', ' ').replace('\u200f', '').replace('\u200e', '').strip()
        for d in '()[]':                      # "\\(" as typed in the editor means "\("
            t = t.replace(BS + BS + d, BS + d)
        out.append(t)
    return out


def is_formula(t):
    """A line that is mostly LaTeX: it has a command or a math delimiter and little English prose."""
    if is_he(t) or not (TEX_CMD.search(t) or t in (BS + '[', BS + ']')):
        return False
    prose = re.sub(r'\\[A-Za-z]+|\{[^}]*\}', ' ', t)
    return len(re.findall(r'\b[A-Za-z]{3,}\b', prose)) < 6


def is_prose(t):
    return bool(t) and not is_he(t) and not is_formula(t) and len(re.findall(r'[A-Za-z]{2,}', t)) >= 6


def split(lines):
    he, en, in_en, in_math = [], [], False, False
    for k, t in enumerate(lines):
        nxt = next((x for x in lines[k + 1:] if x), '')
        if not in_en and t and not is_he(t) and not is_formula(t) and is_prose(nxt):
            in_en = True                      # a short English heading right before the English prose
        if re.fullmatch(r'[-–—_=]{3,}', t):
            continue
        if re.fullmatch(r'(#+\s*)?\**\s*ENGLISH\s*:?\s*\**', t, re.I):
            in_en = True; continue
        if in_math or t.startswith(BS + '[') or is_formula(t):
            (en if in_en else he).append(t)
            if t.startswith(BS + '['): in_math = True
            if t.endswith(BS + ']'): in_math = False
            continue
        if is_he(t):
            he.append(t); continue
        if not t:
            (en if in_en else he).append(''); continue
        if in_en or 'English' in t or len(re.findall(r'[A-Za-z]{2,}', t)) >= 6:
            in_en = True; en.append(t)
        else:
            he.append(t)
    clean = lambda xs: '\n'.join(xs).strip('\n').split('\n') if any(x for x in xs) else []
    return clean(he), clean(en)


def inline(t):
    out = []
    for k, seg in enumerate(re.split(r'\\\((.+?)\\\)', t)):
        if k % 2:
            out.append(f'<span class="math" dir="ltr" data-tex="{html.escape(seg)}">{html.escape(seg)}</span>')
        else:
            parts = html.escape(seg).split('**')
            out.append(''.join(f'<b>{p}</b>' if i % 2 else p for i, p in enumerate(parts)))
    return ''.join(out)


def body(lines):
    out, ul, math = [], [], None

    def flush():
        if ul:
            out.append('<ul>' + ''.join(f'<li dir="auto">{x}</li>' for x in ul) + '</ul>'); ul.clear()

    for t in lines:
        if math is not None or t.startswith(BS + '['):
            math = (math or []) + [t]
            if t.endswith(BS + ']'):
                tex = ' '.join(math).strip()[2:-2].strip()
                flush()
                out.append(f'<div class="math display" dir="ltr" data-tex="{html.escape(tex)}">{html.escape(tex)}</div>')
                math = None
            continue
        if t.startswith('- ') or t.startswith('* '):
            ul.append(inline(t[2:])); continue
        flush()
        if not t:
            out.append('<div class="gap"></div>')
        elif t.lstrip().startswith('#'):
            out.append(f'<h3 dir="auto">{inline(t.lstrip().lstrip("#").strip().strip("*"))}</h3>')
        else:
            out.append(f'<p dir="auto">{inline(t)}</p>')
    if math:
        out.append('<p dir="ltr">' + html.escape(' '.join(math)) + '</p>')
    flush()
    return ''.join(out)


CSS = """
@page { size: A4; margin: 16mm 16mm 18mm; }
* { box-sizing: border-box; }
body { margin: 0; color: #1d2733; font: 11.5pt/1.5 %(body)s; }
section { page-break-after: always; }
section:last-child { page-break-after: auto; }
.top { display: flex; align-items: baseline; gap: 10px; border-bottom: 1.5px solid #1D5AA6; padding-bottom: 6px; margin-bottom: 10px; }
.num { font: 600 11pt 'Public Sans', 'Liberation Sans', sans-serif; color: #1D5AA6; letter-spacing: 1px; white-space: nowrap; }
.title { font: 600 17pt/1.25 %(head)s; color: #0F1C2B; }
.sub { font: 10pt 'Public Sans', 'Liberation Sans', sans-serif; color: #627080; margin: -4px 0 8px; }
img { display: block; width: 100%%; border: 1px solid #D5DCE3; border-radius: 4px; margin: 0 0 10px; }
p { margin: 0 0 6px; text-align: %(align)s; }
li { text-align: %(align)s; margin-bottom: 3px; }
ul { margin: 0 0 6px; padding-%(start)s: 18px; }
h3 { font: 600 12pt/1.35 %(head)s; color: #1D5AA6; margin: 8px 0 4px; text-align: %(align)s; }
.math { unicode-bidi: isolate; }
.math.display { display: block; margin: 4px 0 8px; text-align: center; }
math { font-size: 1.05em; }
.gap { height: 4px; }
.empty { color: #8a96a3; font-style: italic; }
"""

KATEX_RUN = ('<script>document.querySelectorAll(".math").forEach(e => { try { katex.render(e.dataset.tex, e, '
             '{displayMode: e.classList.contains("display"), output: "mathml", throwOnError: false}); } catch (_) {} });</script>')


def main():
    order = json.load(open(os.path.join(DECK, 'project/deck.json'), encoding='utf-8'))['order']
    os.makedirs(OUT, exist_ok=True)
    thumbs = os.path.join(OUT, 'thumbs'); os.makedirs(thumbs, exist_ok=True)
    data = []
    for n, sid in enumerate(order, 1):
        h = open(os.path.join(DECK, 'project/slides', sid + '.html'), encoding='utf-8').read()
        tm = re.search(r'<h[12][^>]*>([\s\S]*?)</h[12]>', h) or re.search(r'class="divtitle"[^>]*>([\s\S]*?)</p>', h)
        title = re.sub(r'\s+', ' ', html.unescape(re.sub(r'<[^>]+>', ' ', tm.group(1)))).strip() if tm else ''
        if not title:   # no heading on the slide: its eyebrow label ("01 · RESEARCH QUESTION")
            em = re.search(r'class="eyebrow"[^>]*>([\s\S]*?)</p>', h)
            title = re.sub(r'^\s*\d+\s*·\s*', '', html.unescape(re.sub(r'<[^>]+>', '', em.group(1)))).strip().capitalize() if em else sid
        hm = re.search(r'<p[^>]*dir="rtl"[^>]*>([\s\S]*?)</p>', h)
        he_title = re.sub(r'[\u2066-\u2069]', '', html.unescape(re.sub(r'<[^>]+>', '', hm.group(1)))).strip() if hm else ''
        he, en = split(notes_lines(h))
        jpg = os.path.join(thumbs, sid + '.jpg')
        subprocess.run(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-y', '-i', os.path.join(RENDER, 'png', sid + '.png'),
                        '-vf', 'scale=1600:-1', '-q:v', '3', jpg], check=True)
        data.append({'n': n, 'id': sid, 'title': title, 'he_title': he_title, 'he': he, 'en': en})
    json.dump(data, open(os.path.join(OUT, 'notes_split.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    fonts = open(os.path.join(RENDER, 'fonts/all.css'), encoding='utf-8').read().replace(
        'url(/fonts/', 'url(' + os.path.join(os.path.abspath(RENDER), 'fonts') + '/')
    for lang in ('he', 'en'):
        rtl = lang == 'he'
        css = CSS % {'body': "'Liberation Sans', Arial, sans-serif" if rtl else "'Public Sans', 'Liberation Sans', sans-serif",
                     'head': "'Frank Ruhl Libre', 'Liberation Serif', serif" if rtl else "'EB Garamond', 'Liberation Serif', serif",
                     'align': 'right' if rtl else 'left', 'start': 'right' if rtl else 'left'}
        pages = []
        for d in data:
            lines = d[lang]
            label = f'שקף {d["n"]}' if rtl else f'SLIDE {d["n"]}'
            title = (d['he_title'] or d['title']) if rtl else d['title']
            sub = f'<p class="sub" dir="ltr" style="text-align:right">{html.escape(d["title"])}</p>' if rtl and d['he_title'] else ''
            notes = body(lines) if lines else f'<p class="empty">{"אין הערות בעברית לשקף הזה." if rtl else "No English notes for this slide."}</p>'
            pages.append(f'<section><div class="top"><span class="num">{label}</span><span class="title">{html.escape(title)}</span></div>{sub}'
                         f'<img src="thumbs/{d["id"]}.jpg" alt="">{notes}</section>')
        doc = (f'<!doctype html><html lang="{lang}" dir="{"rtl" if rtl else "ltr"}"><head><meta charset="utf-8">'
               f'<title>{"הערות דובר" if rtl else "Speaker notes"}</title><style>{fonts}\n{css}</style></head><body>{"".join(pages)}'
               + (f'<script src="file://{os.path.abspath(KATEX)}"></script>{KATEX_RUN}' if KATEX else '') + '</body></html>')
        open(os.path.join(OUT, f'speaker_notes_{lang}.html'), 'w', encoding='utf-8').write(doc)
    print('slides', len(data))


if __name__ == '__main__':
    main()
