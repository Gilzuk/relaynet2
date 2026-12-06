# Speaker notes, one file per language

- `speaker_notes_he.pdf`: the Hebrew notes only, right to left (47 pages).
- `speaker_notes_en.pdf`: the English notes only, left to right (41 pages).

One page per slide (a few long slides run to a second page): slide number, title (the slide's Hebrew
title line in the Hebrew file), a thumbnail of the slide, and that slide's notes as they stand in the
deck (version 210, 40 slides). Formulas written in LaTeX in the notes are rendered.

Built by `defense/deck-tools/make_notes_pdfs.py` from the deck files and slide renders, then printed
to PDF with Chromium; `notes_split.json` is the Hebrew/English split it used. The same split feeds
`defense/pptx/slides_he.json` and `slides_en.json`, from which `build_pptx.py RH_DIR OUT.pptx
slides_he.json` builds a PowerPoint with only the Hebrew (or English) notes. Those two PowerPoint
files were sent to the author and are not committed (about 11 MB each).

Slides 7, 8 and 23 have notes at the deck's 4,000-character limit; slide 23's end mid-word.
