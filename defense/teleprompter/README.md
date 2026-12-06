# Teleprompter: speaker notes over the slide

Published page: https://claude.ai/artifact/As42y5yxuE1G4qdMLnxZJ2 (private until shared).

The slide fills the screen. The speaker notes sit over it in a see-through dark band, at the top by
default (close to the camera), in Hebrew (right to left) or English (left to right), in large type.
They can scroll by themselves at a set speed, or be scrolled by hand.

## Use
- **Presenter tab:** open the page. A clicker or the arrow keys / Page Up / Page Down change slides.
  Space starts or stops scrolling, `[` `]` set the speed, `↑` `↓` scroll by hand, `L` switches the
  language, `+` `−` change the text size, `T` moves the band to the top or the bottom, `H` hides it,
  and `F` goes full screen. The Glass and Height sliders set how see-through and how tall the band is.
- **Audience tab:** open the same page a second time and press **Audience view** (or `A`): slide
  only, no notes. Share or project that tab; it follows the presenter tab's slide changes
  (BroadcastChannel, with a localStorage fallback; both tabs must be in the same browser). `Esc`
  turns it back into a presenter tab.
- Settings (language, size, glass, height, position, speed, current slide) are remembered per browser.

## Files
- `index.html`: the page.
- `notes.json`: per slide `{n, img, title, he_title, he[], en[]}`, the deck's notes split by language.
- `slides/NN-<id>.jpg`: 1600 px pictures of the deck's slides.
- `build.py`: rebuilds `notes.json` (and the slide pictures) from `../notes/notes_split.json` and the
  thumbnails `../deck-tools/make_notes_pdfs.py` writes. Rerun it after the deck's notes change, then
  republish the page with the same files.

Current content: deck version 216 notes (40 slides); slide pictures from version 215, unchanged since.
