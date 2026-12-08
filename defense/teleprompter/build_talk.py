#!/usr/bin/env python3
"""Teleprompter text = the recorded 51-minute talk.

  python3 build_talk.py

For each of the 32 talk slides, the notes are the narration exactly as recorded
(../video/notes_talk.json in Hebrew, ../video/notes_talk_en.json in English), followed by that
slide's examiner Q&A taken from the deck's speaker notes (../notes/notes_split.json, from the first
"If asked" / "Possible examiner questions" line on). Authoring remarks in the deck notes ("points for
scientific accuracy" and the like) are left out. The eight backup slides and the references keep their
deck notes unchanged. Writes notes.json next to this file; slide pictures are not touched.
"""
import json, os, re

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, '..')
split = json.load(open(os.path.join(ROOT, 'notes', 'notes_split.json'), encoding='utf-8'))
talk = {s['id']: s for s in json.load(open(os.path.join(ROOT, 'video', 'notes_talk.json'), encoding='utf-8'))}
talk_en = {s['id']: s for s in json.load(open(os.path.join(ROOT, 'video', 'notes_talk_en.json'), encoding='utf-8'))}

QA = re.compile(r'^\W*(\d+\.\s*)?(אם ישאלו|שאלות אפשריות|If asked|Possible examiner|Likely examiner)')
REMARK = re.compile(r'^\W*(דגש|נקודות לדיוק|נקודה חשובה להגנה|נקודות חשובות להגנה|Notes? for accuracy|Points for)')
HEADING = re.compile(r'^\s*(#|\*\*)')

def qa_tail(lines):
    """Lines from the first Q&A marker on, without authoring-remark blocks."""
    start = next((i for i, l in enumerate(lines) if QA.match(l)), None)
    if start is None: return []
    out, skip = [], False
    for l in lines[start:]:
        if REMARK.match(l): skip = True; continue
        if skip and HEADING.match(l) and not REMARK.match(l): skip = False
        if not skip: out.append(l)
    while out and not out[-1].strip(): out.pop()
    return out

def body(lines):
    out = []
    for l in lines: out += [l, '']
    return out[:-1]

out = []
for d in split:
    img = 'slides/%02d-%s.jpg' % (d['n'], d['id'])
    he, en = d['he'], d['en']
    if d['id'] in talk:
        he = body(talk[d['id']]['lines'])
        en = body(talk_en[d['id']]['lines']) if d['id'] in talk_en else en
        qa_he, qa_en = qa_tail(d['he']), qa_tail(d['en'])
        head = lambda q, h: [] if re.match(r'^\W*(שאלות אפשריות|Possible examiner)', q[0]) else [h]
        if qa_he: he = he + [''] + head(qa_he, '### שאלות ותשובות') + qa_he
        if qa_en and d['id'] in talk_en: en = en + [''] + head(qa_en, '### Questions and answers') + qa_en
    out.append({'n': d['n'], 'img': img, 'title': d['title'], 'he_title': d['he_title'], 'he': he, 'en': en})
json.dump(out, open(os.path.join(HERE, 'notes.json'), 'w', encoding='utf-8'), ensure_ascii=False, separators=(',', ':'))
print('slides', len(out), '| talk slides', sum(d['id'] in talk for d in split))
