#!/usr/bin/env python3
"""Narration script from the deck's own speaker notes.

  python3 notes_from_deck.py [NOTES_SPLIT]

Reads ../notes/notes_split.json (deck-tools/make_notes_pdfs.py splits each slide's notes into Hebrew
and English) and writes notes.json, the Hebrew narration make_videos.py reads: every slide in deck
order, all of its Hebrew text, including the "if asked" answers and the defense points. Dropped, as
not speech: markdown marks, the language labels of headings ("... – עברית", "... – English"),
separator lines and lines that are only a formula (\\[ ... \\] blocks included).
"""
import json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, '..', 'notes', 'notes_split.json')
BS = '\\'
is_he = lambda t: any('\u0590' <= c <= '\u05ff' for c in t)
TEX = re.compile(r'\\[A-Za-z]+')


def is_formula(t):
    if is_he(t) or not (TEX.search(t) or t in (BS + '[', BS + ']')):
        return False
    prose = re.sub(r'\\[A-Za-z]+|\{[^}]*\}', ' ', t)
    return len(re.findall(r'\b[A-Za-z]{3,}\b', prose)) < 6


def speech_lines(lines):
    out, math = [], False
    for t in lines:
        t = t.strip()
        if math or t.startswith(BS + '['):
            math = not t.endswith(BS + ']'); continue
        if not t or re.fullmatch(r'[-–—_=*#\s]{3,}', t) or is_formula(t):
            continue
        head = t.startswith('#')
        t = re.sub(r'^#+\s*', '', t).replace('**', '').strip()
        t = re.sub(r'^[-*•]\s+', '', t)
        if head:   # "השערות המחקר – עברית", "הגדרות האימון – Training Configuration": keep the Hebrew title
            parts = [p.strip() for p in re.split(r'\s[–-]\s', t)]
            keep = [p for p in parts if p and p not in ('עברית', 'English') and (is_he(p) or not any(is_he(q) for q in parts))]
            t = ' – '.join(keep[:1] if any(is_he(p) for p in keep) else keep)
            if not t:
                continue
        out.append(t)
    return out


def main():
    data = json.load(open(SRC, encoding='utf-8'))
    out = [{'id': d['id'], 'title': d['title'], 'he_title': d.get('he_title', ''), 'eyebrow': '',
            'lines': speech_lines(d['he'])} for d in data]
    json.dump(out, open(os.path.join(HERE, 'notes.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('slides', len(out), 'characters', sum(len(l) for s in out for l in s['lines']))


if __name__ == '__main__':
    main()
