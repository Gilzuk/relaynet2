#!/usr/bin/env python3
"""Narration script from the deck's own speaker notes.

  python3 notes_from_deck.py [--talk] [NOTES_SPLIT]

Reads ../notes/notes_split.json (deck-tools/make_notes_pdfs.py splits each slide's notes into Hebrew
and English) and writes notes.json, the Hebrew narration make_videos.py reads: every slide in deck
order, all of its Hebrew text, including the "if asked" answers and the defense points. Dropped, as
not speech: markdown marks, the language labels of headings ("... – עברית", "... – English"),
separator lines and lines that are only a formula (\\[ ... \\] blocks included).

--talk writes notes_talk.json instead: the talk without the question-and-answer material (author,
2026-12-06). Left out: each "אם ישאלו ..." answer, "שאלות אפשריות של הבוחנים", the defense tips
("נקודה חשובה להגנה", "נקודות לדיוק מדעי בהגנה", ...), a section opened by a line that is only a
question ("מדוע נבחרה פונקציית MSE?"), each until the next markdown heading, the label "משפט מעבר
לשקף הבא:" (its sentence stays), advice to the speaker (COACH lines, a closing "כדאי להדגיש ..."
sentence), the slides that are only questions (QA_SLIDES) and the backup slides after 'close'.
"""
import json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
TALK = '--talk' in sys.argv
ARGS = [a for a in sys.argv[1:] if a != '--talk']
SRC = ARGS[0] if ARGS else os.path.join(HERE, '..', 'notes', 'notes_split.json')
BS = '\\'
is_he = lambda t: any('\u0590' <= c <= '\u05ff' for c in t)
TEX = re.compile(r'\\[A-Za-z]+')


def is_formula(t):
    if is_he(t) or not (TEX.search(t) or t in (BS + '[', BS + ']')):
        return False
    prose = re.sub(r'\\[A-Za-z]+|\{[^}]*\}', ' ', t)
    return len(re.findall(r'\b[A-Za-z]{3,}\b', prose)) < 6


QA = re.compile(r'^(אם ישאלו|שאלות אפשריות של הבוחנים|נקודה חשובה להגנה|נקודות חשובות להגנה|נקודות לדיוק מדעי|דגשים לדיוק מדעי|דגש לדיוק מדעי)')
COACH = re.compile(r'^(כדאי |מומלץ |זהו משפט מעבר|בהצגה בעל פה)')   # advice to the speaker, not speech
QA_SLIDES = {'b-vnet-questions', 'b-coded-questions', 'b-ml'}


def bare(t):
    return re.sub(r'^[#*\s\u00a0]+', '', t).replace('**', '').strip()


def is_question_head(t):
    b = bare(t)
    return b.endswith('?') and len(b) < 90 and re.match(r'^(מדוע|למה|האם)\s', b) is not None


def speech_lines(lines, talk=False):
    out, math, skip = [], False, False
    for t in lines:
        t = t.strip()
        if talk:
            b = bare(t)
            if QA.match(b) or is_question_head(t):
                skip = True; continue
            if skip and t.startswith('#'):
                skip = False
            if skip:
                continue
            if re.fullmatch(r'משפט מעבר לשקף הבא:?', b) or COACH.match(b):
                continue
            # coaching inside a content line: the label goes, the advice sentence goes, the content stays
            t = re.sub(r'^(\*\*)?ה?מסר המרכזי להגנה:(\*\*)?\s*', '', t)
            t = re.sub(r'\s*כדאי להדגיש[^.]*\.?\s*$', '', t).strip()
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
    if TALK:   # the talk ends at 'close'; the backup slides are for questions (author, 2026-12-06)
        data = data[:[d['id'] for d in data].index('close') + 1]
    out = [{'id': d['id'], 'title': d['title'], 'he_title': d.get('he_title', ''), 'eyebrow': '',
            'lines': speech_lines(d['he'], TALK)} for d in data if not (TALK and d['id'] in QA_SLIDES)]
    name = 'notes_talk.json' if TALK else 'notes.json'
    json.dump(out, open(os.path.join(HERE, name), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    print('slides', len(out), 'characters', sum(len(l) for s in out for l in s['lines']))


if __name__ == '__main__':
    main()
