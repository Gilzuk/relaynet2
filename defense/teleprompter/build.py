#!/usr/bin/env python3
"""Rebuild the teleprompter's data from the speaker-notes split.

  python3 build.py [NOTES_SPLIT] [THUMBS_DIR]

NOTES_SPLIT defaults to ../notes/notes_split.json (written by deck-tools/make_notes_pdfs.py); THUMBS_DIR
is that script's thumbs/ folder (1600 px JPGs, one per slide id). Writes notes.json and, when THUMBS_DIR
is given, slides/NN-<id>.jpg next to this file. index.html reads both.
"""
import json, os, shutil, sys

HERE = os.path.dirname(os.path.abspath(__file__))
split = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, '..', 'notes', 'notes_split.json')
thumbs = sys.argv[2] if len(sys.argv) > 2 else ''
data = json.load(open(split, encoding='utf-8'))
out = []
for d in data:
    img = 'slides/%02d-%s.jpg' % (d['n'], d['id'])
    if thumbs:
        os.makedirs(os.path.join(HERE, 'slides'), exist_ok=True)
        shutil.copyfile(os.path.join(thumbs, d['id'] + '.jpg'), os.path.join(HERE, img))
    out.append({'n': d['n'], 'img': img, 'title': d['title'], 'he_title': d['he_title'], 'he': d['he'], 'en': d['en']})
json.dump(out, open(os.path.join(HERE, 'notes.json'), 'w', encoding='utf-8'), ensure_ascii=False, separators=(',', ':'))
print('slides', len(out))
