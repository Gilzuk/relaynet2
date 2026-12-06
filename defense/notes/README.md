# Speaker notes, one file per language

- `speaker_notes_he.pdf`: the Hebrew notes only, right to left (60 pages).
- `speaker_notes_en.pdf`: the English notes only, left to right (51 pages).

Each slide starts a new page (long notes run on): slide number, title (the slide's Hebrew title line in
the Hebrew file), the slide at full text width, and that slide's notes as they stand in the
deck (version 212, 40 slides). Formulas written in LaTeX in the notes are rendered.

Built by `defense/deck-tools/make_notes_pdfs.py` from the deck files and slide renders, then printed
to PDF with Chromium; `notes_split.json` is the Hebrew/English split it used. The same split feeds
`defense/pptx/slides_he.json` and `slides_en.json`, from which `build_pptx.py RH_DIR OUT.pptx
slides_he.json` builds a PowerPoint with only the Hebrew (or English) notes. Those two PowerPoint
files were sent to the author and are not committed (about 11 MB each).

Slides 7 and 8 have notes at the deck's 4,000-character limit. Slide 23's notes were cut mid-word by
that limit; version 211 completes the sentence (3,998 characters), and any text after it is not recoverable.

The PowerPoint files built by `build_pptx.py` (including `defense/RelayNet_Defense.pptx`) show each slide as
a picture, so their slides cannot be edited. For an editable PowerPoint with real text, tables and the
speaker notes, use the deck's own export: the download icon at the top right of the deck, then
"PowerPoint, current fonts (.pptx)" or "PowerPoint, basic fonts (.pptx)".
