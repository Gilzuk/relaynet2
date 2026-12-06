# Narrated defense slides

Turns the defense deck's Hebrew speaker notes into narrated video clips. This is presentation
material only. It reads no simulation results and changes none.

| File | What it is |
|---|---|
| `notes.json` | The Hebrew narration: every slide of the deck in order, its Hebrew speaker notes as speech. Written by `notes_from_deck.py`. |
| `notes_from_deck.py` | Builds `notes.json` from `../notes/notes_split.json` (the deck's notes split by language). |
| `slides/<id>.png` | Each slide rendered at 1920×1080 with the deck's fonts and figures. |
| `make_videos.py` | Synthesizes the notes with Google Cloud Text-to-Speech (he-IL) and builds the videos. |
| `player_template.html` | Player page; the script fills in the clip list. |

## Run

Current narration (deck v217, 40 slides, 2026-12-06): refresh the deck's notes split first
(`deck-tools/make_notes_pdfs.py`), then

```bash
python3 notes_from_deck.py                                        # notes.json from ../notes/notes_split.json
python3 make_videos.py --backend google --diction plain --check-diction   # free: lists English words left
python3 make_videos.py --backend google --diction plain --voice <he-IL voice>
```

`--diction plain` with Google uses the same diction as ElevenLabs: Hebrew as written, vowel marks
only on PRON and NIQQUD_WORDS (ממסר), every English word in vocalized Hebrew letters, and the
diction check before any paid request. Earlier recordings were moved to `out-prev-38slides/`.

Needs `ffmpeg` and a Google Cloud API key with the Text-to-Speech API enabled. The key comes
from the session's network secret for `texttospeech.googleapis.com` or from the environment
variable `GOOGLE_TTS_API_KEY`. The script never prints it.

```bash
python3 make_videos.py --list-voices          # he-IL voices available to the key
python3 make_videos.py                        # default: a male Chirp3-HD voice, else WaveNet
python3 make_videos.py --voice he-IL-Wavenet-B --rate 0.95
python3 make_videos.py --only isi,cost        # rebuild single clips
python3 make_videos.py --backend silent       # pipeline test with silent audio, writes test-out/
```

Output goes to `out/` (git-ignored): `clips/NN-<id>.mp4` with matching `.vtt` subtitles,
`defense-talk.mp4` (the slides up to `close`, with chapters), `defense-backup.mp4` (the backup slides after it) and
`index.html`. Each sentence's audio is cached in `cache/` by voice, rate and text, so a re-run
does not pay for it again.

Acronyms are sent to the voice in Hebrew transliteration (MLP → "אֶם אֶל פִּי"). The rules
are the same as on the rehearsal page. The subtitles keep the original text.

## ElevenLabs voices

`--backend elevenlabs` uses the ElevenLabs text-to-speech API instead of Google. The key is never
in the code or the repo: it is a network secret on the cloud environment for `api.elevenlabs.io`
(header `xi-api-key`), which the session's proxy injects. `ELEVENLABS_API_KEY` is the fallback.

```bash
python3 make_videos.py --backend elevenlabs --list-models            # which models list Hebrew ("HAS he")
python3 make_videos.py --backend elevenlabs --list-voices            # voice ids in the account
python3 make_videos.py --backend elevenlabs --voice <voice_id> --only question   # one-slide test
python3 make_videos.py --backend elevenlabs --voice <voice_id> --lang en
```

Without `--model`, the first of `eleven_v3`, `eleven_multilingual_v2`, `eleven_flash_v2_5`,
`eleven_turbo_v2_5` whose language list includes the narration language is used. Audio comes back
as 24 kHz PCM, the pipeline's own format, and each sentence is cached as `cache/el-<hash>.wav` by
(model, voice, language, text). Output goes to `out-elevenlabs/` or `out-en-elevenlabs/`
(git-ignored), so the Google clips are kept. `--style` (SSML) is Google-only.

Hebrew with ElevenLabs uses the author's diction, and the script refuses `--diction basic` or
`--acronyms latin` there. Since the author's stress test (2026-12-06), the default is `--diction
plain`: Hebrew words go out as written, because unvocalized text was the version with the right stress
(be-FO-al, bee-TZA'-ti); only the ambiguous words of PRON get vowel marks. `--diction full` is the
earlier mode, described in the next points. A word the author hears misread in plain text goes into
`NIQQUD_WORDS` in `make_videos.py` (a pattern, so all prefixed and plural forms are covered) and then
gets Dicta's vowel marks in full spelling while the rest stays plain. First entry, 2026-12-06: ממסר
("mimsar", not "mimeser"), with ממסור; 168 occurrences in 21 forms in the current notes.


- every Hebrew word is vocalized by Dicta's Nakdan, with the author's PRON overrides;
- every English word and acronym is sent in vocalized Hebrew letters (TERMS_HE, ACR_HE, VOC_HE, and
  since 2026-12-06 EN_HE for every other English word in the notes, part by part for hyphenated
  compounds; acronyms and single letters by English letter name), so the voice says it the Israeli way,
  with no English accent. In the current 40-slide notes no English-letter word is left. LaTeX remnants
  are read too: |h₂|² as "the absolute value of h 2 squared", markup such as \mathrm{} dropped;
- the names hidden from Dicta come back with fixed vowel marks (NAMES_VOC), and a one-letter prefix
  before a term (ה־MLP, ב־SNR) gets its vowel, so it is not read as a letter name.
- two marks the voice misread in the author's listening test (2026-12-06) are rewritten: qamatz
  qatan as a full holam (כׇּל → כּוֹל; it said "kela"), and the furtive patach under a final ח as an
  aleph with patach before it (נִסּוּחַ → נִסּוּאַח; it said "nisuch"). The furtive patach under a final
  ע (מוֹפִיעַ) is left as Dicta writes it.
- full spelling with niqqud: Dicta returns the defective spelling and drops the ו and י of the
  author's text (בפועל → בְּפֹעַל, ביצעתי → בִּצַּעְתִּי). The voice then got the stress and vowels
  wrong ("befoa-L", "be-tza-ti"), so the original letters are put back around Dicta's vowels
  (בְּפוֹעַל, בִּיצַּעְתִּי). Words that do not align letter by letter (doubled ו/י, as in השוואה) keep
  Dicta's form. Stress itself is not marked: Whisper cannot hear it, so the author's ear is the check.

Before any paid request the script checks every sentence it is about to send. If any word still has
Latin letters (or, with `--diction full`, no vowel marks), it lists them with their slides and stops. `--check-diction` runs
only this check (no TTS). On the current notes it finds none. Numbers stay as digits.

`notes.json` and `notes_en.json` still hold the 38-slide notes from before the deck was reordered;
they need refreshing from the current 40-slide deck before a full re-recording.
