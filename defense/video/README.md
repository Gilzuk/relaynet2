# Narrated defense slides

Turns the defense deck's Hebrew speaker notes into narrated video clips. This is presentation
material only. It reads no simulation results and changes none.

| File | What it is |
|---|---|
| `notes.json` | Slide ids, titles and speaker notes, extracted from the Slides artifact (24 slides). |
| `slides/<id>.png` | Each slide rendered at 1920×1080 with the deck's fonts and figures. |
| `make_videos.py` | Synthesizes the notes with Google Cloud Text-to-Speech (he-IL) and builds the videos. |
| `player_template.html` | Player page; the script fills in the clip list. |

## Run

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
`defense-talk.mp4` (slides 1–20, with chapters), `defense-backup.mp4` (slides 21–24) and
`index.html`. Each sentence's audio is cached in `cache/` by voice, rate and text, so a re-run
does not pay for it again.

Acronyms are sent to the voice in Hebrew transliteration (MLP → "אֶם אֶל פִּי"). The rules
are the same as on the rehearsal page. The subtitles keep the original text.
