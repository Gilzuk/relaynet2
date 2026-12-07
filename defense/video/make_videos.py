#!/usr/bin/env python3
"""Narrated slide videos for the RelayNet defense deck.

Reads the deck's speaker notes (notes.json, extracted from the Slides artifact) and the rendered
slides (slides/<id>.png, 1920x1080), synthesizes each sentence with Google Cloud Text-to-Speech
(he-IL), and builds, under out/ (git-ignored):
  clips/NN-<id>.mp4 + .vtt     one clip per slide (slide image + narration; Hebrew subtitles)
  defense-talk.mp4             slides 1..20 (the talk) in one file, with chapter markers
  defense-backup.mp4           the four backup slides
  index.html                   player page (from player_template.html) listing the clips
Audio for every sentence is cached by (voice, rate, text), so re-runs never re-bill a sentence.

The API key is never handled here: the session's network proxy injects it for
texttospeech.googleapis.com (a placeholder header is sent and replaced). If the key lives in an
environment variable instead, set GOOGLE_TTS_API_KEY.

  python3 make_videos.py --list-voices
  python3 make_videos.py [--voice he-IL-...] [--rate 1.0] [--only isi,cost]
  python3 make_videos.py --backend silent      # pipeline test only: silent audio, writes to test-out/
  python3 make_videos.py --lang en             # English narration from notes_en.json, writes to out-en/
  python3 make_videos.py --backend elevenlabs --list-models   # ElevenLabs models and their languages
  python3 make_videos.py --backend elevenlabs --list-voices   # voices in the ElevenLabs account
  python3 make_videos.py --backend elevenlabs --voice <voice_id> [--model eleven_v3] [--lang en]
                                               # ElevenLabs narration, writes to out-elevenlabs/ (out-en-elevenlabs/)
ElevenLabs: the key is never handled here either. The proxy injects it for api.elevenlabs.io (header
xi-api-key, saved as a network secret on the environment); ELEVENLABS_API_KEY is the fallback.

Hebrew narration chosen by the author (2026-12-04): version 3 of the diction test, i.e. WaveNet-D
(male) with full niqqud at normal pitch and pace, plain text (no SSML). The calibrated --style author
(WaveNet-B 3.7 semitones lower, SSML contour) sounded metallic and is no longer used. Kept from the
Whisper measurement on WaveNet-B: acronyms in Hebrew letters (WaveNet read "AF" as the word אף) and
the PRE rewrites.
  python3 make_videos.py --voice he-IL-Wavenet-D --acronyms hebrew
"""
import argparse, base64, hashlib, io, json, os, re, ssl, subprocess, sys, time, urllib.request, urllib.error, wave

HERE = os.path.dirname(os.path.abspath(__file__))
NOTES = os.path.join(HERE, 'notes.json')
PNG = os.path.join(HERE, 'slides')
TEMPLATE = os.path.join(HERE, 'player_template.html')
API = 'https://texttospeech.googleapis.com/v1'
RATE_HZ = 24000

HE = {
    'cover': 'שער', 'question': 'שאלת המחקר', 'vnet-position': 'העבודה הקרובה: ViterbiNet', 'vnet-evidence': 'מה התוצאות אומרות על ViterbiNet', 'system': 'מודל המערכת', 'relays': 'שמונת הממסרים',
    'hypotheses': 'חמש ההשערות', 'd-canonical': 'פתיח: ההשוואה הבסיסית', 'canonical': 'תוצאות ההשוואה הבסיסית',
    'size': 'גודל המודל מול אורך החלון', 'd-memory': 'פתיח: ערוצים עם זיכרון', 'isi': 'ערוץ עם הד קבוע',
    'baselines': 'MMSE ומודלים רציפים', 'pilots': 'תקציב הפיילוטים', 'd-cost': 'פתיח: עלות וקידוד',
    'cost': 'עלות חישוב ועיכוב', 'coded': 'המחקר עם הקוד', 'd-conclusions': 'פתיח: מסקנות',
    'verdicts': 'מה יצא מההשערות', 'contribution': 'התרומה', 'limits': 'המגבלות', 'close': 'סיכום ותודה',
    'arch-classical': 'ארכיטקטורה: AF ו־DF', 'arch-mlp': 'ארכיטקטורה: MLP', 'arch-hybrid': 'ארכיטקטורה: היברידי',
    'arch-vae': 'ארכיטקטורה: VAE', 'arch-transformer': 'ארכיטקטורה: Transformer', 'arch-mamba-s6': 'ארכיטקטורה: Mamba-S6',
    'arch-mamba2': 'ארכיטקטורה: Mamba-2', 'hyperparams': 'היפר־פרמטרים של כל הרשתות', 'datasets': 'סטים של נתונים ומספר אימונים', 'training': 'על מה אומנו ותוצאות האימון',
    'b-af': 'גיבוי: למה ה־AF חלש', 'b-df': 'גיבוי: הנוסחה של DF', 'b-stats': 'גיבוי: איך מדווחת אי־ודאות',
    'b-reruns': 'גיבוי: הרצות חוזרות', 'b-vnet-questions': 'ViterbiNet: שאלות צפויות של הבוחנים',
    'fa0b6cea': 'העבודה הקרובה: ViterbiNet', 'b-coded-questions': 'קידוד: שאלות על מדדים מותאמים', 'b-ml': 'גיבוי: שאלות של חוקר בינה מלאכותית', 'refs': 'מקורות',
}

# Speech-only text. The subtitles keep the notes as written.
# 1) Vowel marks on words a Hebrew voice can read two ways (הגבר: hagbar, not ha-gever).
#    Phrases come first, so "מידע חלקי" (partial) is not caught by "חלקי" (divided by).
PRON = [
    ('מידע חלקי', 'מֵידָע חֶלְקִי'), ('דו־', 'דוּ '),
    ('שיושמו', '\u05e9\u05b6\u05c1\u05d9\u05bc\u05d5\u05bc\u05e9\u05c2\u05de\u05d5\u05bc'),   # 2026-12-06 (author): she-yu-smu: shin at the start, sin in the second ש
    ('את השערות 1 עד 4', 'את השערות אחת עד ארבע'),   # 2026-12-06 (author): a gap between two digits was heard as a glitch; said in words
    ('1. הראשונה, בפרק 5', 'הראשונה, בפרק 5'), ('2. השנייה, בפרק 6', 'השנייה, בפרק 6'), ('3. הקבוצה השלישית', 'הקבוצה השלישית'),   # 2026-12-06 (author): a jump between the three numbered groups; the list digits are dropped
    ('למילה ״שמימשתי״', 'למילה ״מימשתי״'), ('שמימשתי', 'שאני מימשתי'),   # the vowel-marked form still came out wrong
    ('מימוש', 'מִימּוּשׁ'), ('הגבר', 'הַגְבָּר'), ('ההגבר', 'הַהַגְבָּר'),   # were inside the comment above until 2026-12-06
    ('מגביר', 'מַגְבִּיר'), ('ההספק', 'הַהֶסְפֵּק'), ('המקלט', 'הַמַּקְלֵט'), ('השערה', 'הַשְׂעָרָה'),
    ('והשערה', 'וְהַשְׂעָרָה'), ('השערות', 'הַשְׂעָרוֹת'), ('מההשערות', 'מֵהַהַשְׂעָרוֹת'), ('מכיר', 'מַכִּיר'),
    ('שמכיר', 'שֶׁמַּכִּיר'), ('שמכירים', 'שֶׁמַּכִּירִים'), ('השונות', 'הַשּׁוֹנוּת'), ('מעבדות', 'מְעַבְּדוֹת'),
    ('המדומה', 'הַמְּדוּמֶּה'), ('הממשי', 'הַמַּמָּשִׁי'), ('מנרמל', 'מְנַרְמֵל'), ('ומנרמל', 'וּמְנַרְמֵל'),
    ('הנרמול', 'הַנִּרְמוּל'), ('מחלק', 'מְחַלֵּק'), ('לחלק', 'לַחֵלֶק'), ('במקדם', 'בִּמְקַדֵּם'),
    ('המקדם', 'הַמְּקַדֵּם'), ('מקדמים', 'מְקַדְּמִים'), ('מכויל', 'מְכוּיָּל'), ('אומנו', 'אוּמְּנוּ'),
    ('אומן', 'אוּמַּן'), ('מלאמן', 'מִלְּאַמֵּן'), ('הופ', 'הוֹפּ'), ('בהופ', 'בְּהוֹפּ'), ('הופים', 'הוֹפִּים'),
    ('ההופים', 'הַהוֹפִּים'), ('גלאים', 'גַּלָּאִים'), ('לגלאים', 'לְגַלָּאִים'), ('מסנן', 'מַסְנֵן'),
    ('משדר', 'מְשַׁדֵּר'), ('ומשדר', 'וּמְשַׁדֵּר'), ('ולשדר', 'וּלְשַׁדֵּר'), ('מפענח', 'מְפַעְנֵחַ'),
    ('המפענח', 'הַמְּפַעְנֵחַ'), ('למפענח', 'לַמְּפַעְנֵחַ'), ('רצפה', 'רִצְפָּה'), ('הרצפה', 'הָרִצְפָּה'),
    ('ומשערך', 'וּמְשַׁעֲרֵךְ'), ('עיוור', 'עִיוֵּר'), ('עיוות', 'עִיוּוּת'), ('מפגר', 'מְפַגֵּר'),
    ('הכפלות', 'הַכְפָּלוֹת'), ('הפירוק', 'הַפֵּירוּק'), ('כשמפרקים', 'כְּשֶׁמְּפָרְקִים'), ('תקני', 'תִּקְנִי'),
    ('החציונית', 'הַחֶצְיוֹנִית'), ('המזווגות', 'הַמְּזוּוָּגוֹת'), ('חריצי', 'חֲרִיצֵי'), ('האפנון', 'הָאִפְנוּן'),
    ('הערכתי', 'הֶעֱרַכְתִּי'), ('ניסחתי', 'נִיסַּחְתִּי'), ('שניסחתי', 'שֶׁנִּיסַּחְתִּי'), ('ואימתתי', 'וְאִימַּתְּתִּי'),
    ('מבוקר', 'מְבוּקָּר'), ('המבוקר', 'הַמְּבוּקָּר'), ('מבסס', 'מְבַסֵּס'), ('חסם', 'חֶסֶם'), ('חסמים', 'חֲסָמִים'),
    ('ברווח', 'בְּרֶוַח'), ('ורווח', 'וְרֶוַח'), ('לרווח', 'לְרֶוַח'), ('סמך', 'סֶמֶךְ'), ('הסמך', 'הַסֶּמֶךְ'),
    ('מחולל', 'מְחוֹלֵל'), ('גמא', 'גַּמָּא'), ('חלקי', 'חֶלְקֵי'), ('בחזקת', 'בְּחֶזְקַת'), ('מעצם', 'מֵעֶצֶם'),
    ('מפושטות', 'מְפוּשָּׁטוֹת'), ('כשמחקו', 'כְּשֶׁמָּחֲקוּ'), ('שיחזור', 'שֶׁיַּחֲזוֹר'), ('כשחזור', 'כְּשִׁחְזוּר'),
    ('בהנחיית', 'בְּהַנְחָיַית'), ('העדות', 'הָעֵדוּת'), ('מוכר', 'מוּכָּר'), ('מובהק', 'מוּבְהָק'),
    ('הוגנים', 'הוֹגְנִים'), ('הוגנת', 'הוֹגֶנֶת'),
]
_HEB = 'ְ-ׇא-ת'
_PRON = [(re.compile(f'(?<![{_HEB}])' + re.escape(a) + f'(?![{_HEB}])'), b) for a, b in PRON]

# 2) Acronyms stay in English letters (a listening test preferred "AF" to any Hebrew spelling),
#    with a hyphen after a Hebrew prefix (ה-MLP). Latin names are spelled in Hebrew.
RULES = [
    (r'ViterbiNet', 'ויטרבי נט'), (r'Viterbi', 'ויטרבי'), (r'Mamba', 'מאמבה'), (r'Transformer', 'טרנספורמר'),
    (r'Rayleigh', 'ריילי'), (r'Wilcoxon', 'וילקוקסון'), (r'overfitting', 'אוֹבֶרפיטינג'), (r'\bseed\b', 'סיד'),
    (r'\bGray\b', 'גריי'), (r'cGAN', 'C-GAN'), (r'Es/N0', 'E s חֶלְקֵי N אפס'), (r'\|h\|', 'הערך המוחלט של h'),
    (r'\bdB\b', 'דציבל'), (r'\b2P\b', '2 P'), (r'ד״ר', 'דוקטור'), (r'־', '-'), ('‏', ''),
]
# 3) Full vocalization (niqqud) of every Hebrew word by Dicta's Nakdan, so the voice does not
#    have to guess. Dicta is right on everyday words but not on some technical terms (it reads
#    הגבר as ha-gever), so the PRON forms above override it word by word. Names are replaced by
#    placeholders before the request and restored after it; results are cached in cache/.
NAKDAN = 'https://nakdan-u1-0.loadbalancer.dicta.org.il/api'
NAMES = {'גיל צוקרמן': 'QNAMEA', 'אנטולי חינה': 'QNAMEB'}
PRE = [('SNR^=1/(Pzf-1)', 'SNR המשוערך שווה אחת חלקי P ZF פחות אחת'),
       # said in Hebrew (author, 2026-12-06): the English phrase came out garbled
       ('ו-Early Stopping', 'ותנאי עצירה מוקדם'), ('ה-Early Stopping', 'תנאי העצירה המוקדם'),
       ('Early Stopping', 'תנאי עצירה מוקדם'), ('early stopping', 'תנאי עצירה מוקדם'), ('שימו לב למילה ״שמימשתי״.', 'שימו לב לניסוח: ״השיטות שבניתי״.'), ('שמימשתי', 'שאני בניתי'), ('ד״ר', 'דוקטור')]
OVERRIDE = {a: b for a, b in PRON if ' ' not in a and '־' not in a and '״' not in a and a != 'שמימשתי'}
# Phrases whose reading depends on context: 'חלקי' after 'מידע' is the adjective חֶלְקִי (partial),
# not חֶלְקֵי (divided by), which the word override above gives. Hidden from Dicta like the names.
PHRASES = {'מידע חלקי': ('QPHRASEA', 'מֵידָע חֶלְקִי')}

def nakdan(text, cache):
    h = hashlib.sha256(('nakdan|' + text).encode()).hexdigest()[:24]
    p = os.path.join(cache, 'nakdan-' + h + '.json')
    if not os.path.exists(p):
        body = {'task': 'nakdan', 'data': text, 'genre': 'modern', 'addmorph': False, 'keepqq': True,
                'nodageshdefmem': False, 'patachma': False, 'keepmetagim': False}
        req = urllib.request.Request(NAKDAN, data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
        for attempt in range(5):
            try:
                with urllib.request.urlopen(req, context=_ctx(), timeout=60) as r:
                    data = json.load(r); break
            except (urllib.error.URLError, ConnectionError, TimeoutError, OSError):
                if attempt == 4: raise
                time.sleep(2 ** attempt)
        json.dump(data, open(p, 'w', encoding='utf-8'), ensure_ascii=False)
    return json.load(open(p, encoding='utf-8'))

ACR_HE = [
    # network names by their English names, digits included (author, 2026-12-06): Mamba two, Mamba S six
    (r'Mamba-S6', 'מָאמְבָּה אֶס סִיקְס'), (r'Mamba-?2(?![0-9])', 'מָאמְבָּה טוּ'),
    (r'Es/N0', 'אִי אֶס חֶלְקֵי אֶן אֶפֶס'), (r'\|h\|', 'הָעֵרֶךְ הַמֻּחְלָט שֶׁל אֵייץ׳'), (r'cGAN', 'סִי גָאן'),
    (r'estimate-and-forward', 'אֶסְטִימֵייט אֶנְד פוֹרְוַורְד'), (r'\bBCJR\b', 'בִּי סִי גֵ׳יי אָר'), (r'\bLS\b', 'אֶל אֶס'),
    (r'\bMAP\b', 'מָאפּ'), (r'\bKL\b', 'קֵיי אֶל'), (r'\bS6\b', 'אֶס סִיקְס'), (r'\bAdam\b', 'אָדָם'),
    (r'\bMMSE\b', 'אֶם אֶם אֶס אִי'), (r'\bQPSK\b', 'קְיוּ פִּי אֶס קֵיי'), (r'\bBPSK\b', 'בִּי פִּי אֶס קֵיי'),
    (r'\bDFE\b', 'דִי אֶף אִי'), (r'\bMLP\b', 'אֶם אֶל פִּי'), (r'\bSNR\b', 'אֶס אֶן אָר'), (r'\bBER\b', 'בִּי אִי אָר'),
    (r'\bVAE\b', 'וִי אֵיי אִי'), (r'\bCMA\b', 'סִי אֶם אֵיי'), (r'\bAF\b', 'אֵיי אֶף'), (r'\bDF\b', 'דִי אֶף'),
    (r'\bReLU\b', 'רֶלוּ'), (r'\btanh\b', 'טַנְגֶּנְס הִיפֶּרְבּוֹלִי'), (r'\b2P\b', '2 פִּי'), (r'\bP\b', 'פִּי'), (r'\bp\b', 'פִּי'),
    (r'\bt\b', 'טִי'), (r'\by\b', 'וַאי'), (r'σ', 'סִיגְמָא'), (r'β', 'בֵּטָא'),
]

# 2c) English terms kept in English in the Hebrew notes (author's choice, 2026-12-05), said by the
#     Hebrew voice from Hebrew letters with English pronunciation. Longest first.
TERMS_HE = [
    ('depthwise convolution', 'דֶפְּת׳וַויְז קוֹנְבוֹלוּשֶׁן'),
    ('residual connections', 'רֶזִידְיוּאַל קוֹנֶקְשֶׁנְס'),
    ('positional encoding', 'פּוֹזִישֶׁנַל אֶנְקוֹדִינְג'),
    ('residual connection', 'רֶזִידְיוּאַל קוֹנֶקְשֶׁן'),
    ('layer normalization', 'לֵייֶר נוֹרְמָלַיזֵיישֶׁן'),
    ('state-space model', 'סְטֵייט סְפֵּייס מוֹדֶל'),
    ('channel magnitude', 'צֶ׳נֶל מֶגְנִיטְיוּד'),
    ('gradient clipping', 'גְרֵיידְיֶנְט קְלִיפִּינְג'),
    ('held-out windows', 'הֶלְד אָאוּט וִינְדוֹאוּז'),
    ('temporal context', 'טֶמְפּוֹרַל קוֹנְטֶקְסְט'),
    ('sequence models', 'סִיקְוֶונְס מוֹדֶלְס'),
    ('scalar MAP rule', 'סְקֵיילַר מָאפּ רוּל'),
    ('matched decoder', 'מֶצ׳ְט דִיקוֹדֶר'),
    ('Rayleigh fading', 'רֵיילִי פֵיידִינְג'),
    ('crossover point', 'קְרוֹסְאוֹבֶר פּוֹיְנְט'),
    ('blind equalizer', 'בְּלַיינְד אִיקְוָולַייזֶר'),
    ('sequence model', 'סִיקְוֶונְס מוֹדֶל'),
    ('sliding window', 'סְלַיידִינְג וִינְדוֹ'),
    ('posterior mean', 'פּוֹסְטִירְיוֹר מִין'),
    ('selective scan', 'סֶלֶקְטִיב סְקֶן'),
    ('reduced-state', 'רִידְיוּסְד סְטֵייט'),
    ('soft estimate', 'סוֹפְט אֶסְטִימֵייט'),
    ('least squares', 'לִיסְט סְקְוֶוירְס'),
    ('learned maps', 'לֶרְנְד מֶפְּס'),
    ('latent space', 'לֵייטֶנְט סְפֵּייס'),
    ('learned map', 'לֶרְנְד מֶפּ'),
    ('lower bound', 'לוֹאֶר בָּאוּנְד'),
    ('error floor', 'אֶרוֹר פְלוֹר'),
    ('latent code', 'לֵייטֶנְט קוֹד'),
    ('likelihoods', 'לַייקְלִיהוּדְס'),
    ('reliability', 'רִילַייַאבִּילִיטִי'),
    ('half-duplex', 'הַאף דוּפְּלֶקְס'),
    ('feedforward', 'פִיד פוֹרְוַורְד'),
    ('Monte Carlo', 'מוֹנְטֶה קַרְלוֹ'),
    ('deep fades', 'דִיפּ פֵיידְס'),
    ('size sweep', 'סַייז סְוִויפּ'),
    ('projection', 'פְּרוֹגֶ׳קְשֶׁן'),
    ('quadrature', 'קְוָודְרָטְשֶׁר'),
    ('scalar MAP', 'סְקֵיילַר מָאפּ'),
    ('equalizer', 'אִיקְוָולַייזֶר'),
    ('recursion', 'רִיקֶרְשֶׁן'),
    ('attention', 'אֶטֶנְשֶׁן'),
    ('expansion', 'אֶקְסְפֶּנְשֶׁן'),
    ('estimator', 'אֶסְטִימֵייטוֹר'),
    ('selective', 'סֶלֶקְטִיב'),
    ('hold out', 'הוֹלְד אָאוּט'),
    ('in-phase', 'אִין פֵייז'),
    ('trellis', 'טְרֶלִיס'),
    ('encoder', 'אֶנְקוֹדֶר'),
    ('decoder', 'דִיקוֹדֶר'),
    ('control', 'קוֹנְטְרוֹל'),
    ('penalty', 'פֶּנַלְטִי'),
    ('sigmoid', 'סִיגְמוֹאִיד'),
    ('linear', 'לִינְיָאר'),
    ('fading', 'פֵיידִינְג'),
    ('trials', 'טְרַייאַלְס'),
    ('bounds', 'בָּאוּנְדְס'),
    ('kernel', 'קֶרְנֶל'),
    ('heads', 'הֶדְס'),
    ('state', 'סְטֵייט'),
    ('batch', 'בֶּאצ׳'),
    ('seeds', 'סִידְס'),
    ('trial', 'טְרַייאַל'),
    ('gate', 'גֵייט'),
    ('loss', 'לוֹס'),
    ('MLSE', 'אֶם אֶל אֶס אִי'),
    ('scan', 'סְקֶן'),
    ('residual', 'רֶזִידְיוּאַל'),
    ('ISI', 'אַיי אֶס אַיי'),
    ('SiLU', 'סִילוּ'),
    ('MSE', 'אֶם אֶס אִי'),
    ('SSD', 'אֶס אֶס דִי'),
    ('C', 'סִי'),
    ('A', 'אֵיי'),
]
# 2h) Every other English word in the Hebrew notes (author, 2026-12-06: all English words, not only the
#     listed terms), in Hebrew letters with Israeli pronunciation. Hyphenated compounds go part by part;
#     acronyms and single letters are spelled by English letter name. A word in none of these stays in
#     Latin letters, and the diction check then lists it.
EN_HE = {
    # added 2026-12-06 for the deck v217 notes
    'accuracy': 'אַקוּרַסִי', 'batches': 'בֶּאצֶ׳ז', 'confidence': 'קוֹנְפִידֶנְס', 'early': 'אֶרְלִי',
    'fully': 'פוּלִי', 'intervals': 'אִינְטֶרְוָולְס', 'multi': 'מַלְטִי', 'penalty': 'פֶּנַלְטִי',
    'perceptron': 'פֶּרְסֶפְּטְרוֹן', 'reproducibility': 'רִיפְּרוֹדוּסִיבִּילִיטִי', 'robustness': 'רוֹבַּסְטְנֶס',
    'softmax': 'סוֹפְטְמֶקְס', 'stopping': 'סְטוֹפִּינְג', 'system': 'סִיסְטֶם', 'length': 'לֶנְגְת׳',
    'matters': 'מֶטֶרְס', 'more': 'מוֹר', 'than': 'דֶן',
    'ablation': 'אַבְּלֵיישֶׁן', 'amplify': 'אַמְפְּלִיפַיי', 'and': 'אֶנְד', 'forward': 'פוֹרְוַורְד',
    'argmax': 'אַרְג מַקְס', 'at': 'אֶט', 'attention': 'אֶטֶנְשֶׁן', 'autoencoder': 'אוֹטוֹ אֶנְקוֹדֶר',
    'batch': 'בֶּאצ׳', 'beta': 'בֵּטָא', 'beyond': 'בִּיוֹנְד', 'bias': 'בַּיְיאַס', 'blind': 'בְּלַיינְד',
    'block': 'בְּלוֹק', 'canonical': 'קָנוֹנִיקָל', 'channel': 'צֶ׳נֶל', 'chunked': 'צָ׳אנְקְט',
    'classifiers': 'קְלָסִיפַיירְס', 'clipping': 'קְלִיפִּינְג', 'commit': 'קוֹמִיט', 'compact': 'קוֹמְפַּקְט',
    'comparison': 'קוֹמְפֶּרִיסוֹן', 'conditional': 'קוֹנְדִישֶׁנָל', 'configuration': 'קוֹנְפִיגוּרֵיישֶׁן',
    'connection': 'קוֹנֶקְשֶׁן', 'convolution': 'קוֹנְבוֹלוּשֶׁן', 'cross': 'קְרוֹס', 'entropy': 'אֶנְטְרוֹפִּי',
    'decision': 'דִיסִיזְ׳ן', 'decode': 'דִיקוֹד', 'decoder': 'דִיקוֹדֶר', 'deep': 'דִיפּ', 'delay': 'דִילֵיי',
    'denoiser': 'דִינוֹיְזֶר', 'depthwise': 'דֶפְּת׳וַויְז', 'destination': 'דֶסְטִינֵיישֶׁן',
    'detection': 'דִיטֶקְשֶׁן', 'detectors': 'דִיטֶקְטוֹרְס', 'elbo': 'אֶלְבּוֹ', 'encoder': 'אֶנְקוֹדֶר',
    'encoding': 'אֶנְקוֹדִינְג', 'end': 'אֶנְד', 'to': 'טוּ', 'equalization': 'אִיקְוָולַיְזֵיישֶׁן',
    'error': 'אֶרוֹר', 'estimate': 'אֶסְטִימֵייט', 'fade': 'פֵייד', 'fades': 'פֵיידְס', 'fading': 'פֵיידִינְג',
    'feedforward': 'פִיד פוֹרְוַורְד', 'fixed': 'פִיקְסְד', 'gain': 'גֵיין', 'floor': 'פְלוֹר',
    'forcing': 'פוֹרְסִינְג', 'gan': 'גָאן', 'gate': 'גֵייט', 'gating': 'גֵייטִינְג',
    'generalization': 'גֶ׳נֶרָלַיְזֵיישֶׁן', 'gradient': 'גְרֵיידְיֶנְט', 'half': 'הַאף', 'duplex': 'דוּפְּלֶקְס',
    'hard': 'הַארְד', 'heuristic': 'הְיוּרִיסְטִיק', 'hybrid': 'הַייבְּרִיד', 'hyperparameters': 'הַייפֶּר פָּרָמֶטֶרְס',
    'in': 'אִין', 'phase': 'פֵייז', 'inference': 'אִינְפֶרֶנְס', 'kernel': 'קֶרְנֶל', 'latency': 'לֵייטֶנְסִי',
    'latent': 'לֵייטֶנְט', 'layer': 'לֵייֶר', 'learning': 'לֶרְנִינְג', 'least': 'לִיסְט',
    'likelihoods': 'לַייקְלִיהוּדְס', 'loss': 'לוֹס', 'magnitude': 'מֶגְנִיטְיוּד', 'mapping': 'מֶפִּינְג',
    'matched': 'מֶצ׳ְט', 'mathrm': '', 'mean': 'מִין', 'memory': 'מֶמוֹרִי', 'mismatch': 'מִיסְמֶאץ׳',
    'model': 'מוֹדֶל', 'based': 'בֵּייסְד', 'models': 'מוֹדֶלְס', 'multiplications': 'מוּלְטִיפְּלִיקֵיישֶׁנְס',
    'normalization': 'נוֹרְמָלַיְזֵיישֶׁן', 'overfitting': 'אוֹבֶרְפִיטִינְג', 'paired': 'פֵּירְד', 'per': 'פֶּר',
    'pilots': 'פַּיילוֹטְס', 'positional': 'פּוֹזִישֶׁנָל', 'posterior': 'פּוֹסְטִירְיוֹר', 'power': 'פָּאוֶור',
    'probabilistic': 'פְּרוֹבַּבִּילִיסְטִיק', 'quadrature': 'קְוָודְרָטְשֶׁר', 'random': 'רֶנְדוֹם',
    'rate': 'רֵייט', 'reduced': 'רִידְיוּסְד', 'state': 'סְטֵייט', 'relay': 'רִילֵיי',
    'reparameterization': 'רִיפָּרָמֶטְרִיזֵיישֶׁן', 'representation': 'רֶפְּרֶזֶנְטֵיישֶׁן',
    'residual': 'רֶזִידְיוּאָל', 'scalar': 'סְקֵיילָר', 'scan': 'סְקֶן', 'scheduler': 'סְקֶדְיוּלֶר',
    'seed': 'סִיד', 'seeds': 'סִידְס', 'selective': 'סֶלֶקְטִיב', 'sequence': 'סִיקְוֶנְס', 'set': 'סֶט',
    'setup': 'סֶט אַפּ', 'sigma': 'סִיגְמָא', 'sigmoid': 'סִיגְמוֹאִיד', 'signal': 'סִיגְנָל',
    'symbol': 'סִימְבּוֹל', 'single': 'סִינְגֶל', 'size': 'סַייז', 'skip': 'סְקִיפּ', 'sliding': 'סְלַיידִינְג',
    'window': 'וִינְדוֹ', 'soft': 'סוֹפְט', 'source': 'סוֹרְס', 'space': 'סְפֵּייס', 'squares': 'סְקְוֶוירְס',
    'studies': 'סְטָאדִיז', 'supplementary': 'סַפְּלֶמֶנְטָרִי', 'sweep': 'סְוִויפּ', 'the': 'דָה',
    'times10': 'כָּפוּל עֶשֶׂר', 'trellis': 'טְרֶלִיס', 'training': 'טְרֵיינִינְג', 'unit': 'יוּנִיט',
    'validation': 'וָלִידֵיישֶׁן', 'variable': 'וֶרְיָאבֶּל', 'variance': 'וֶרְיָאנְס',
    'variational': 'וֶרְיֵיישֶׁנָל', 'with': 'וִית׳', 'zero': 'זִירוֹ',
}
LETTER_HE = dict(zip('abcdefghijklmnopqrstuvwxyz', ['אֵיי', 'בִּי', 'סִי', 'דִי', 'אִי', 'אֶף', 'גִ׳י', 'אֵייץ׳',
    'אַיי', 'גֵ׳יי', 'קֵיי', 'אֶל', 'אֶם', 'אֶן', 'אוֹ', 'פִּי', 'קְיוּ', 'אָר', 'אֶס', 'טִי', 'יוּ', 'וִי',
    'דַּאבְּל יוּ', 'אֶקְס', 'וַאי', 'זֶד']))

def en_to_he(tok):
    out = []
    for p in [x for x in tok.strip('-').split('-') if x]:
        k = p.lower()
        if k in EN_HE:
            out.append(EN_HE[k]); continue
        m = re.fullmatch(r'([A-Za-z]{1,2})(\d+)', p)
        if m:
            out.append(' '.join(LETTER_HE[c] for c in m.group(1).lower()) + ' ' + m.group(2)); continue
        if (p.isupper() or len(p) <= 2) and p.isalpha():
            out.append(' '.join(LETTER_HE[c] for c in k)); continue
        return None
    return ' '.join(x for x in out if x)

_TERMS = [(re.compile(r'(?<![A-Za-z])' + re.escape(a) + r'(?![A-Za-z])'), b) for a, b in TERMS_HE]

# 2d) Strict diction (ElevenLabs, Hebrew): every word vocalized, every English word in Hebrew letters.
#     Names restored after Dicta get fixed vowel marks, and the Latin names that RULES would otherwise
#     turn into bare Hebrew letters after the niqqud step get vocalized forms here first.
NAMES_VOC = {'QNAMEA': 'גִּיל צוּקֶרְמָן', 'QNAMEB': 'אָנָטוֹלִי חִינָה'}
VOC_HE = [
    (r'ViterbiNet', 'וִיטֶרְבִּי נֶט'), (r'Viterbi', 'וִיטֶרְבִּי'), (r'Mamba', 'מָאמְבָּה'),
    (r'Transformer', 'טְרַנְסְפוֹרְמֶר'), (r'Rayleigh', 'רֵיילִי'), (r'Wilcoxon', 'וִילְקוֹקְסוֹן'),
    (r'overfitting', 'אוֹבֶרְפִיטִינְג'), (r'\bseed\b', 'סִיד'), (r'\bGray\b', 'גְרֵיי'), (r'\bdB\b', 'דֶצִיבֶּל'),
]
PREFIX2_VOC = {'וה': 'וְהַ', 'מה': 'מֵהַ', 'שה': 'שֶׁהַ', 'וב': 'וּבְ', 'ול': 'וּלְ', 'לכ': 'לְכְ'}
_PREFIX2 = re.compile('(?<![\u05b0-\u05c7\u05d0-\u05ea])(' + '|'.join(PREFIX2_VOC) + ')[-\u05be]\\s*(?=[\u05d0-\u05ea]|[A-Za-z0-9])')
PREFIX_VOC = {'ה': 'הַ', 'ב': 'בְּ', 'ו': 'וְ', 'ל': 'לְ', 'מ': 'מֵ', 'ש': 'שֶׁ', 'כ': 'כְּ'}
_PREFIX = re.compile('(?<![\u05b0-\u05c7\u05d0-\u05ea])([הבולמשכ])[-\u05be]\\s*(?=([\u05d0-\u05ea][\u05b0-\u05c7]*)|[A-Za-z0-9])')

def _prefix_voc(m):
    # ו before shva or ב/מ/פ is "u" (וּ); ב, כ, ל before shva take hiriq (בִּ, כִּ, לִ)
    p, nxt = m.group(1), m.group(2) or ''
    shva = '\u05b0' in nxt
    if p == 'ו' and (shva or (nxt[:1] in 'במפ' and nxt)): return 'וּ'
    if p in 'בכל' and shva: return {'ב': 'בִּ', 'כ': 'כִּ', 'ל': 'לִ'}[p]
    return PREFIX_VOC[p]
_NIQQUD = re.compile('[\u05b0-\u05bc\u05c1\u05c2\u05c7]')

# 2e) Marks an ElevenLabs Hebrew voice misreads even with niqqud (author's listening test, 2026-12-06):
#     qamatz qatan was read as "a" (כׇּל came out "kela"), and the furtive patach under a final ח was
#     dropped (נִסּוּחַ came out "nisuch"). Qamatz qatan becomes a full holam (כּוֹל), and the furtive
#     patach is written as an aleph with patach before the ח (נִסּוּאַח), so it reads "nisu-ach".
_QQ = re.compile('([\u05d0-\u05ea])([\u05b0-\u05c6]*)\u05c7([\u05b0-\u05c6]*)')
_GANUV_HET = re.compile('(?<=[\u05b0-\u05c7\u05d0-\u05ea])ח([\u05b0-\u05b6\u05b8-\u05c6]*)\u05b7([\u05b0-\u05c6]*)(?![\u05b0-\u05c7\u05d0-\u05ea])')

# 2f) Full spelling with niqqud (author's listening test, 2026-12-06: בְּפֹעַל was stressed at the end,
#     "befoa-L" instead of "be-FO-al"). Dicta returns the defective spelling and drops the ו and י that
#     the author's text has (בפועל -> בְּפֹעַל, ניסוח -> נִסּוּחַ). The voice learned stress from ordinary
#     full-spelling text, so the letters of the original word are put back around Dicta's vowels:
#     holam -> וֹ, kubutz -> וּ, qamatz qatan -> וֹ, and a dropped י after hiriq, tsere or segol.
#     A word that does not align letter by letter keeps Dicta's form.
_CLUSTER = re.compile('[\u05d0-\u05ea][\u0591-\u05c7]*')

# 2g) Words the author heard misread in plain text; in plain diction they get Dicta's vowel marks.
#     2026-12-06: ממסר read "mimeser" instead of "mimsar" (all forms: הממסר, בממסר, ממסרים, ממסור ...).
NIQQUD_WORDS = [re.compile('ממס[רו]')]

def to_male(src, voc):
    clusters = _CLUSTER.findall(voc)
    sl = [c for c in src if '\u05d0' <= c <= '\u05ea']
    if ''.join(c[0] for c in clusters) == ''.join(sl) or ''.join(_CLUSTER.findall(voc)) != voc.replace('\u05be', ''):
        return voc
    out, i = [], 0
    for k, ch in enumerate(sl):
        if i < len(clusters) and clusters[i][0] == ch:
            out.append(clusters[i]); i += 1; continue
        if ch in 'וי' and k and sl[k - 1] == ch and out and out[-1][0] == ch:
            continue                                   # doubled ו/י of full spelling (מקווים): one letter in the niqqud form
        if not out or ch not in 'וי':
            return voc
        prev = out[-1]
        if ch == 'ו':
            mark = next((m for m in ('\u05b9', '\u05bb', '\u05c7') if m in prev), None)
            if not mark:
                return voc
            out[-1] = prev.replace(mark, '')
            out.append('וּ' if mark == '\u05bb' else 'וֹ')
        else:
            if not any(m in prev for m in ('\u05b4', '\u05b5', '\u05b6')):
                return voc
            out.append('י')
    return ''.join(out) if i == len(clusters) else voc

def fix_vowels(t):
    t = _QQ.sub(lambda m: m.group(1) + m.group(2) + m.group(3) + 'וֹ', t)
    return _GANUV_HET.sub(lambda m: 'אַח' + m.group(1) + m.group(2), t)

def diction_leftovers(t):
    """What a Hebrew voice would not read the author's way: Latin-letter words (English accent)
    and Hebrew words with no vowel marks."""
    latin = re.findall(r'[A-Za-z][A-Za-z0-9\-]*', t)
    bare = [w for w in re.findall('[\u05b0-\u05c7\u05d0-\u05ea\u05f3\u05f4\u0027]+', t)
            if re.search('[\u05d0-\u05ea]', w) and not _NIQQUD.search(w)]
    return latin, bare

# 2h) 2026-12-07 (author): every form of ממסר is read as Hebrew again, me-SAR (plural mem-sa-RIM), with
#     explicit vowels so the voice cannot fall back to mim-SER. A prefix attaches plainly.
#     (2026-12-06 it was the English word RELAY, ריליי; superseded.)
_RELAY_RX = re.compile('(?<![\u05d0-\u05ea])([\u05d0-\u05ea]*?)(ממסרים|ממסרי|ממסר|ממסור)(?![\u05d0-\u05ea])')
_RELAY_FORMS = {'ממסרים': 'מֵמְסָרִים', 'ממסרי': 'מֵמְסְרֵי', 'ממסר': 'מֵמְסָר', 'ממסור': 'מִמְסוּר'}   # tsere: the author's pick

def _relay_sub(t):
    return _RELAY_RX.sub(lambda m: m.group(1) + _RELAY_FORMS[m.group(2)], t)

# 2h') 2026-12-07 (author): numbers with a thousands comma are spelled out the Hebrew way:
#     3,000 = שלושת אלפים (construct form + אלפים for 3-10 thousand), 24,001 = עשרים וארבע אלף ואחד
#     (counting forms above ten thousand, as the author says them).
_ONES = ['', 'אַחַת', 'שְׁתַּיִם', 'שָׁלוֹשׁ', 'אַרְבַּע', 'חָמֵשׁ', 'שֵׁשׁ', 'שֶׁבַע', 'שְׁמוֹנֶה', 'תֵּשַׁע']
_TEENS = ['עֶשֶׂר', 'אַחַת עֶשְׂרֵה', 'שְׁתֵּים עֶשְׂרֵה', 'שְׁלוֹשׁ עֶשְׂרֵה', 'אַרְבַּע עֶשְׂרֵה', 'חֲמֵשׁ עֶשְׂרֵה', 'שֵׁשׁ עֶשְׂרֵה',
          'שְׁבַע עֶשְׂרֵה', 'שְׁמוֹנֶה עֶשְׂרֵה', 'תְּשַׁע עֶשְׂרֵה']
_TENS = ['', '', 'עֶשְׂרִים', 'שְׁלוֹשִׁים', 'אַרְבָּעִים', 'חֲמִשִּׁים', 'שִׁשִּׁים', 'שִׁבְעִים', 'שְׁמוֹנִים', 'תִּשְׁעִים']
_HUNDREDS = ['', 'מֵאָה', 'מָאתַיִם', 'שְׁלוֹשׁ מֵאוֹת', 'אַרְבַּע מֵאוֹת', 'חֲמֵשׁ מֵאוֹת', 'שֵׁשׁ מֵאוֹת', 'שְׁבַע מֵאוֹת',
             'שְׁמוֹנֶה מֵאוֹת', 'תְּשַׁע מֵאוֹת']
_THOUSANDS = {1: 'אֶלֶף', 2: 'אַלְפַּיִם', 3: 'שְׁלוֹשֶׁת אֲלָפִים', 4: 'אַרְבַּעַת אֲלָפִים', 5: 'חֲמֵשֶׁת אֲלָפִים',
              6: 'שֵׁשֶׁת אֲלָפִים', 7: 'שִׁבְעַת אֲלָפִים', 8: 'שְׁמוֹנַת אֲלָפִים', 9: 'תִּשְׁעַת אֲלָפִים', 10: 'עֲשֶׂרֶת אֲלָפִים'}

def _he_below_1000(n, last_one='אַחַת'):
    parts = []
    if n >= 100: parts.append(_HUNDREDS[n // 100]); n %= 100
    if 10 <= n < 20: parts.append(_TEENS[n - 10]); n = 0
    elif n >= 20: parts.append(_TENS[n // 10]); n %= 10
    if n: parts.append(last_one if n == 1 else _ONES[n])
    if len(parts) > 1: parts[-1] = 'וְ' + parts[-1]
    return ' '.join(parts)

def he_number(n):
    th, rest = divmod(n, 1000)
    if th == 0: return _he_below_1000(rest)
    head = _THOUSANDS.get(th) or (_he_below_1000(th) + ' אֶלֶף')
    if not rest: return head
    tail = _he_below_1000(rest, last_one='אֶחָד')
    if ' ' not in tail and not tail.startswith('ו'): tail = 'וְ' + tail
    return head + ' ' + tail

_NUM_RX = re.compile(r'(?<![\d.,])(\d{1,3}(?:,\d{3})+)(?![\d]|[.,]\d)')

def _numbers_sub(t):
    def rep(m):
        n = int(m.group(1).replace(',', ''))
        return he_number(n) if n < 1000000 else m.group(1)    # millions are not spelled out
    return _NUM_RX.sub(rep, t)

# 2i) 2026-12-06 (author-approved table): terms the voice mispronounced, fixed before vocalization.
#     Hebrew forms take full vowels and keep a Hebrew prefix plain; English terms become Hebrew spellings.
#     מפושטת (simplified) is said as the English word SIMPLE, סִימְפֶּל.
_TERM_PREFIX = r'(ה|ו|ב|ל|כ|ש|וה|וב|שה|לה|בה|וכ|כש|וכש)?'
_HEB_TERMS = [
    ('ממשיים', 'מִמְשִׁיִּים'), ('ממשי', 'מִמְשִׁי'),
    ('קלטים', 'קְלָטִים'), ('קלט', 'קֶלֶט'),
    ('פלטים', 'פְּלָטִים'), ('פלט', 'פֶּלֶט'),
    ('מפושטת', 'סִימְפֶּל'),
]
_HEB_TERM_RX = [(re.compile('(?<![\u05d0-\u05ea])' + _TERM_PREFIX + '(' + a + ')(?![\u05d0-\u05ea])'), b)
                for a, b in _HEB_TERMS]
_EN_TERMS = [(re.compile(r'\bMamba\b'), 'מַמְבָּה'), (re.compile(r'\bTransformer\b'), 'טְרַנְסְפּוֹרְמֶר'),
             (re.compile(r'\bResidual\b'), 'רֶזִידוּאַל')]

def _terms_sub(t):
    for rx, b in _EN_TERMS: t = rx.sub(b, t)
    for rx, b in _HEB_TERM_RX:
        t = rx.sub(lambda m, b=b: (m.group(1) or '') + b, t)
    return t

def vocalize(t, cache, acronyms='latin', strict=False, niqqud=True):
    t = _terms_sub(_relay_sub(_numbers_sub(t)))
    for a, b in PRE: t = t.replace(a, b)
    if not niqqud:
        # 'plain' diction (author's stress test, 2026-12-06: unvocalized text was the version with the right
        # stress, be-FO-al and bee-TZA'-ti). Hebrew words stay as written; only the ambiguous words of PRON,
        # and words matching NIQQUD_WORDS (Dicta's marks, full spelling), get vowel marks. English terms
        # still go out in vocalized Hebrew letters below.
        if any(rx.search(t) for rx in NIQQUD_WORDS):
            for a, b in NAMES.items(): t = t.replace(a, b)
            out = []
            for w in nakdan(t, cache):
                word, opts = w.get('word', ''), w.get('options') or []
                if not w.get('sep') and opts and any(rx.search(word) for rx in NIQQUD_WORDS):
                    o = (opts[0][0] if isinstance(opts[0], list) else opts[0]).replace('|', '').replace('ֽ', '')
                    out.append(to_male(word, o))
                else:
                    out.append(word)
            t = ''.join(out)
            for a, b in NAMES.items(): t = t.replace(b, a)
        for rx, b in _PRON: t = rx.sub(b, t)
        return _finish(t, acronyms, strict)
    for a, b in NAMES.items(): t = t.replace(a, b)
    for a, (q, _) in PHRASES.items(): t = t.replace(a, q)
    out = []
    for w in nakdan(t, cache):
        word = w.get('word', '')
        if word in OVERRIDE: out.append(OVERRIDE[word]); continue
        opts = w.get('options') or []
        if w.get('sep') or not opts: out.append(word); continue
        o = opts[0][0] if isinstance(opts[0], list) else opts[0]
        o = o.replace('|', '').replace('ֽ', '')
        out.append(to_male(word, o) if strict else o)
    t = ''.join(out)
    if strict:
        for q, v in NAMES_VOC.items(): t = t.replace(q, v)
    for a, b in NAMES.items(): t = t.replace(b, a)
    for q, v in PHRASES.values(): t = t.replace(q, v)
    return _finish(t, acronyms, strict)

def _finish(t, acronyms, strict):
    if acronyms == 'hebrew':
        for rx, b in _TERMS: t = rx.sub(b, t)
        for a, b in ACR_HE:
            t = re.sub(a, b, t, flags=re.ASCII) if a.startswith(r'\b') else re.sub(a, b, t)
    if strict:
        for a, b in VOC_HE:
            t = re.sub(a, b, t, flags=re.ASCII) if a.startswith(r'\b') else re.sub(a, b, t)
    for a, b in RULES:
        t = re.sub(a, b, t, flags=re.ASCII) if a.startswith(r'\b') else re.sub(a, b, t)
    if strict:   # LaTeX left in the notes: squares are read as such, the markup itself is dropped
        t = re.sub(r'\^\{?2\}?|²', ' בְּרִבּוּעַ', t)
        t = re.sub(r'\\[()\[\]]|[\\{}]', ' ', t)
    if strict:   # any English word left goes out in Hebrew letters (EN_HE, letter names)
        t = re.sub(r'[A-Za-z][A-Za-z0-9\-]*', lambda m: (lambda r: m.group(0) if r is None else r)(en_to_he(m.group(0))), t)
        t = t.translate(str.maketrans('₀₁₂₃₄₅₆₇₈₉', '0123456789'))
        t = re.sub(r'\|([^|]{1,24})\|', lambda m: 'הָעֵרֶךְ הַמֻּחְלָט שֶׁל ' + re.sub(r'(\D)(\d)$', r'\1 \2', m.group(1).strip()), t)
        t = re.sub(r'  +', ' ', t)
    if strict:   # a one-letter prefix before a term (ה־MLP, ב־SNR) gets its vowel, so it is not read as a letter name
        t = _PREFIX2.sub(lambda m: PREFIX2_VOC[m.group(1)], t)   # two-letter prefixes: וה־MLP, ול־0.003
        t = _PREFIX.sub(_prefix_voc, t)
        t = fix_vowels(t)
    return t

# 4) Falling pitch toward the end of each sentence, the way a person reads aloud (SSML prosody;
#    WaveNet and Standard voices honour it, Chirp voices do not take SSML). Questions keep their rise.
def _esc(t):
    return t.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')

def contour(t, shape='tail', drop='-2st', tail_rate='92%', lift='+1st', rise='+2st', comma_break=0):
    t = t.strip()
    words = t.split(' ')
    if shape == 'flat' or len(words) < 4 or (t.endswith('?') and shape != 'phrase'):
        return f'<speak>{_esc(t)}</speak>'
    if shape == 'tail':
        n = min(3, max(2, len(words) // 4))
        head, tail = ' '.join(words[:-n]), ' '.join(words[-n:])
        return f'<speak>{_esc(head)} <prosody pitch="{drop}" rate="{tail_rate}">{_esc(tail)}</prosody></speak>'
    if shape == 'phrase':                                 # rise before each pause, fall at the sentence end
        clauses = re.split(r'(?<=[,:;])\s+', t)
        out = []
        for j, cl in enumerate(clauses):
            w = cl.split(' ')
            last = j == len(clauses) - 1
            n = min(2 if not last else 3, len(w))
            head, tl = ' '.join(w[:-n]), ' '.join(w[-n:])
            if last and t.endswith('?'):
                out.append(_esc(cl)); continue
            pr = (f'<prosody pitch="{drop}" rate="{tail_rate}">{_esc(tl)}</prosody>' if last
                  else f'<prosody pitch="{rise}">{_esc(tl)}</prosody>' + (f'<break time="{comma_break}ms"/>' if comma_break else ''))
            out.append((_esc(head) + ' ' if head else '') + pr)
        return '<speak>' + ' '.join(out) + '</speak>'
    k = max(1, len(words) // 3)                           # 'arc': a little higher, level, then falling
    a, b, c = ' '.join(words[:k]), ' '.join(words[k:-k]), ' '.join(words[-k:])
    return (f'<speak><prosody pitch="{lift}">{_esc(a)}</prosody> {_esc(b)} '
            f'<prosody pitch="{drop}" rate="{tail_rate}">{_esc(c)}</prosody></speak>')

# 5) Reading style measured from the author's own reading of the calibration passage
#    (analyze_voice.py, 2026-12-03): 3.7 semitones lower and about 20% faster than WaveNet-B,
#    level (not falling) before commas, little extra fall at sentence ends, ~310 ms comma pauses.
STYLES = {
    'author': dict(pitch=-3.7, rate=1.2, shape='phrase', rise='+2.2st', drop='+0st', tail_rate='100%', comma_break=260,
                   gap_sent=0.30, gap_line=0.55),
}

# English narration: letters spelled out so the voice says S N R, not "snur".
RULES_EN = [
    (r'ViterbiNet', 'Viterbi Net'), (r'cGAN', 'C GAN'), (r'Es/N0', 'E s over N zero'), (r'\b2P\b', '2 P'),
    (r'\bMMSE\b', 'M M S E'), (r'\bQPSK\b', 'Q P S K'), (r'\bBPSK\b', 'B P S K'), (r'\bDFE\b', 'D F E'),
    (r'\bMLP\b', 'M L P'), (r'\bSNR\b', 'S N R'), (r'\bBER\b', 'B E R'), (r'\bVAE\b', 'V A E'),
    (r'\bCMA\b', 'C M A'), (r'\bAF\b', 'A F'), (r'\bDF\b', 'D F'), (r'\bdB\b', 'decibels'),
    (r'\bMLSE\b', 'M L S E'), (r'\bBCJR\b', 'B C J R'), (r'\bISI\b', 'I S I'), (r'\bKL\b', 'K L'),
    (r'\bSSD\b', 'S S D'), (r'\bS6\b', 'S six'), (r'\bSiLU\b', 'silu'), (r'\bReLU\b', 'relu'),
]
def say_en(t):
    for a, b in RULES_EN:
        t = re.sub(a, b, t)
    return t

LANGS = {
    'he': {'notes': 'notes.json', 'code': 'he-IL', 'out': 'out', 'sub': 'heb',
           'note': 'הקול: {voice} ({engine}), מתוך הערות הדובר של המצגת. ראשי תיבות ומילים דו־משמעיות נשלחו לקול בתעתיק או בניקוד.'},
    'en': {'notes': 'notes_en.json', 'code': 'en-US', 'out': 'out-en', 'sub': 'eng',
           'note': 'הקול: {voice} ({engine}). הקריינות באנגלית נכתבה באנגלית עבור השקפים, ואינה תרגום של ההערות בעברית.'},
}

def say(t):
    for rx, b in _PRON:
        t = rx.sub(b, t)
    for a, b in RULES:
        t = re.sub(a, b, t, flags=re.ASCII) if a.startswith(r'\b') else re.sub(a, b, t)
    return t

def split_sents(line):
    out, cur = [], ''
    for i, c in enumerate(line):
        cur += c
        if c in '.?!' and (i + 1 == len(line) or line[i + 1].isspace()):
            if c == '.' and re.search(r'(?:^|\s)(?:Dr|Mr|Ms|Prof|vs|e\.g|i\.e)\.$', cur):
                continue                      # an abbreviation, not the end of a sentence
            out.append(cur.strip()); cur = ''
    if cur.strip(): out.append(cur.strip())
    return out

# ---------- TTS backends ----------
def _ctx():
    ca = '/root/.ccr/ca-bundle.crt'
    return ssl.create_default_context(cafile=ca) if os.path.exists(ca) else ssl.create_default_context()

def _req(method, path, body=None):
    key = os.environ.get('GOOGLE_TTS_API_KEY', 'proxy-injected')
    req = urllib.request.Request(API + path, method=method, data=json.dumps(body).encode() if body else None,
                                 headers={'Content-Type': 'application/json; charset=utf-8', 'x-goog-api-key': key})
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, context=_ctx(), timeout=60) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504) and attempt < 4:
                time.sleep(2 ** attempt); continue
            sys.exit(f'Google TTS {e.code}: {e.read().decode(errors="replace")[:800]}')
        except (urllib.error.URLError, ConnectionError, TimeoutError, OSError) as e:
            if attempt == 4: raise
            print(f'  network error ({type(e).__name__}), retrying', file=sys.stderr); time.sleep(2 ** attempt)

def list_voices(code='he-IL'):
    return _req('GET', f'/voices?languageCode={code}').get('voices', [])

def pick_voice(voices):
    male = [v for v in voices if v.get('ssmlGender') == 'MALE']
    for pat in ('Chirp3-HD-Charon', 'Chirp3-HD-Orus', 'Chirp3-HD', 'Chirp-HD', 'Neural2', 'Wavenet', 'Standard'):
        hit = [v['name'] for v in male if pat in v['name']]
        if hit: return sorted(hit)[0]
    if voices: return voices[0]['name']
    sys.exit('No he-IL voices returned by the API.')

def tts_google(text, voice, rate, cache, code='he-IL', ssml=False, pitch=0.0):
    key = (f'{voice}|{rate}|ssml|{text}' if ssml else f'{voice}|{rate}|{text}') + (f'|p{pitch}' if pitch else '')
    h = hashlib.sha256(key.encode()).hexdigest()[:24]
    p = os.path.join(cache, h + '.wav')
    if not os.path.exists(p):
        cfg = {'audioEncoding': 'LINEAR16', 'sampleRateHertz': RATE_HZ}
        if rate != 1.0: cfg['speakingRate'] = rate
        if pitch: cfg['pitch'] = pitch
        inp = {'ssml': text} if ssml else {'text': text}
        r = _req('POST', '/text:synthesize', {'input': inp, 'voice': {'languageCode': code, 'name': voice}, 'audioConfig': cfg})
        with open(p, 'wb') as f: f.write(base64.b64decode(r['audioContent']))
    return read_pcm(p)

def tts_silent(text, *_):
    return b'\x00\x00' * int(RATE_HZ * max(1.0, len(text) / 13.0))   # ~13 chars/s, test only

# ---------- ElevenLabs ----------
EL_API = 'https://api.elevenlabs.io'
EL_MODELS = ('eleven_v3', 'eleven_multilingual_v2', 'eleven_flash_v2_5', 'eleven_turbo_v2_5')   # preference order

class ELError(Exception):
    def __init__(self, code, text): super().__init__(f'ElevenLabs {code}: {text[:800]}'); self.code, self.text = code, text

def _el(method, path, body=None):
    key = os.environ.get('ELEVENLABS_API_KEY', 'proxy-injected')
    headers = {'xi-api-key': key}
    if body is not None: headers['Content-Type'] = 'application/json'
    req = urllib.request.Request(EL_API + path, method=method, headers=headers,
                                 data=json.dumps(body).encode() if body is not None else None)
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, context=_ctx(), timeout=120) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504) and attempt < 4:
                time.sleep(2 ** (attempt + 1)); continue
            raise ELError(e.code, e.read().decode(errors='replace'))
        except (urllib.error.URLError, ConnectionError, TimeoutError, OSError) as e:
            if attempt == 4: raise
            print(f'  network error ({type(e).__name__}), retrying', file=sys.stderr); time.sleep(2 ** attempt)

def el_models():
    return [m for m in json.loads(_el('GET', '/v1/models')) if m.get('can_do_text_to_speech')]

def el_pick_model(lang):
    models = {m['model_id']: m for m in el_models()}
    for mid in EL_MODELS:
        if mid in models and any(l.get('language_id') == lang for l in models[mid].get('languages', [])):
            return mid
    sys.exit(f'No ElevenLabs text-to-speech model in this account lists language "{lang}"; see --list-models.')

def el_voices():
    return json.loads(_el('GET', '/v1/voices')).get('voices', [])

def el_pick_voice():
    vs = el_voices()
    male = [v for v in vs if (v.get('labels') or {}).get('gender') == 'male']
    if male or vs: return (male or vs)[0]['voice_id']
    sys.exit('No voices in the ElevenLabs account.')

def tts_elevenlabs(text, voice, model, cache, lang):
    """One sentence as 24 kHz 16-bit mono PCM, cached by (model, voice, language, text)."""
    h = hashlib.sha256(f'el|{model}|{voice}|{lang}|{text}'.encode()).hexdigest()[:24]
    p = os.path.join(cache, 'el-' + h + '.wav')
    if not os.path.exists(p):
        path = f'/v1/text-to-speech/{voice}?output_format=pcm_{RATE_HZ}'
        body = {'text': text, 'model_id': model, 'language_code': lang}
        try:
            pcm = _el('POST', path, body)
        except ELError as e:
            if e.code not in (400, 422) or 'language' not in e.text.lower(): sys.exit(str(e))
            body.pop('language_code'); pcm = _el('POST', path, body)   # model takes no language_code
        write_wav(p, pcm)
    return read_pcm(p)

def read_pcm(p):
    with wave.open(p, 'rb') as w:
        assert w.getnchannels() == 1 and w.getsampwidth() == 2, p
        if w.getframerate() != RATE_HZ: sys.exit(f'unexpected rate {w.getframerate()} in {p}')
        return w.readframes(w.getnframes())

def silence(sec): return b'\x00\x00' * int(RATE_HZ * sec)
def write_wav(p, pcm):
    with wave.open(p, 'wb') as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(RATE_HZ); w.writeframes(pcm)

def ts(sec):
    ms = int(round(sec * 1000)); h, ms = divmod(ms, 3600000); m, ms = divmod(ms, 60000); s, ms = divmod(ms, 1000)
    return f'{h:02}:{m:02}:{s:02},{ms:03}'

# ---------- build ----------
LEAD, TAIL, GAP_SENT, GAP_LINE = 0.8, 1.2, 0.35, 0.75

def build_slide_audio(slide, tts, say=say):
    pcm, subs, t = bytearray(silence(LEAD)), [], LEAD
    for li, line in enumerate(slide['lines']):
        sents = split_sents(line)
        for si, s in enumerate(sents):
            a = tts(say(s))
            d = len(a) / 2 / RATE_HZ
            subs.append((t, t + d, s)); pcm += a; t += d
            gap = GAP_SENT if si < len(sents) - 1 else (GAP_LINE if li < len(slide['lines']) - 1 else TAIL)
            pcm += silence(gap); t += gap
    return bytes(pcm), subs, t

def ffmpeg(*args):
    subprocess.run(['ffmpeg', '-hide_banner', '-loglevel', 'error', '-y', *args], check=True)

def vtt(subs):
    return 'WEBVTT\n\n' + ''.join(f'{ts(a).replace(",", ".")} --> {ts(b).replace(",", ".")}\n{txt}\n\n' for a, b, txt in subs)

def srt(subs, off=0.0):
    rtl = lambda t: ('\u202b' + t + '\u202c') if any('\u05d0' <= ch <= '\u05ea' for ch in t) else t
    return ''.join(f'{i}\n{ts(a + off)} --> {ts(b + off)}\n{rtl(txt)}\n\n' for i, (a, b, txt) in enumerate(subs, 1))

VIDEO = ['-c:v', 'libx264', '-preset', 'medium', '-tune', 'stillimage', '-crf', '20', '-pix_fmt', 'yuv420p', '-r', '5',
         '-c:a', 'aac', '-b:a', '80k', '-ac', '1', '-c:s', 'mov_text', '-metadata:s:s:0', 'language=heb', '-movflags', '+faststart']

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--backend', choices=['google', 'elevenlabs', 'silent'], default='google')
    ap.add_argument('--model', help='ElevenLabs model id; default: the first of ' + ', '.join(EL_MODELS) + ' that lists the language')
    ap.add_argument('--list-models', action='store_true', help='ElevenLabs: text-to-speech models and their languages')
    ap.add_argument('--check-diction', action='store_true', help='list words that would not be read as vocalized Hebrew, then stop (no TTS)')
    ap.add_argument('--allow-leftovers', action='store_true', help='ElevenLabs Hebrew: synthesize even if the diction check finds leftovers')
    ap.add_argument('--voice'); ap.add_argument('--rate', type=float, default=1.0)
    ap.add_argument('--only', help='comma-separated slide ids')
    ap.add_argument('--list-voices', action='store_true')
    ap.add_argument('--page-only', action='store_true', help='rewrite out/index.html from cached audio, no video encoding')
    ap.add_argument('--lang', choices=sorted(LANGS), default='he')
    ap.add_argument('--notes', help='narration file instead of the language default, e.g. notes_talk.json '
                    '(notes_from_deck.py --talk); output goes to a folder named after it, e.g. out-elevenlabs-talk')
    ap.add_argument('--style', choices=sorted(STYLES), help='SSML reading style for WaveNet/Standard voices')
    ap.add_argument('--diction', choices=['full', 'basic', 'plain'],
                    help='Hebrew: full Dicta niqqud (default for Google), vowel marks on listed words only (basic), or basic with '
                         'English terms in Hebrew letters (plain, default for ElevenLabs)')
    ap.add_argument('--acronyms', choices=['latin', 'hebrew'],
                    help='Hebrew: acronyms as written (AF) or in Hebrew letters (אֵיי אֶף); default hebrew with --style, else latin')
    a = ap.parse_args()
    L = LANGS[a.lang]
    el_lang = L['code'].split('-')[0]
    if a.backend == 'elevenlabs' and a.list_models:
        for m in el_models():
            langs = [l.get('language_id') for l in m.get('languages', [])]
            print(m['model_id'], '|', m.get('name'), '|', ('HAS ' if el_lang in langs else 'no ') + el_lang, '|', ' '.join(langs))
        return
    if a.list_voices:
        if a.backend == 'elevenlabs':
            for v in el_voices():
                lab = v.get('labels') or {}
                print(v['voice_id'], '|', v.get('name'), '|', v.get('category'), '|', lab.get('gender'), lab.get('accent'), lab.get('language') or '')
            return
        for v in list_voices(L['code']): print(v['name'], v.get('ssmlGender'), v.get('naturalSampleRateHertz'))
        return
    data = json.load(open(os.path.join(HERE, a.notes or L['notes']), encoding='utf-8'))
    cache_dir = os.path.join(HERE, 'cache'); os.makedirs(cache_dir, exist_ok=True)
    acr = a.acronyms or ('hebrew' if a.style else 'latin')
    # Strict diction: every English word in vocalized Hebrew letters, LaTeX read as speech, a diction check
    # before any paid request. Always for ElevenLabs Hebrew; for Google Hebrew with --diction plain.
    strict = a.lang == 'he' and (a.backend == 'elevenlabs' or a.diction == 'plain')
    if strict:
        # The author's diction for ElevenLabs: English terms and acronyms in vocalized Hebrew letters, so
        # the voice reads them without an English accent. Hebrew words: plain text by default (the
        # author's stress test, 2026-12-06), or full niqqud with --diction full.
        a.diction = a.diction or 'plain'
        if a.diction == 'basic' or a.acronyms == 'latin':
            sys.exit('ElevenLabs Hebrew narration uses --diction plain or full, with English terms in Hebrew letters.')
        acr = 'hebrew'
    a.diction = a.diction or 'full'
    if a.diction == 'plain' and not strict:
        acr = 'hebrew'
    speak = say_en if a.lang == 'en' else (say if a.diction == 'basic' else
             (lambda t: vocalize(t, cache_dir, acr, strict=strict, niqqud=a.diction == 'full')))
    if strict or a.check_diction:
        # Before any paid request: every sentence as it will be sent, and anything left that is not
        # vocalized Hebrew. Dicta results are cached, so this pass is free after the first run.
        only0 = set(a.only.split(',')) if a.only else None
        left = {}
        for s0 in data:
            if only0 and s0['id'] not in only0: continue
            for line in s0['lines']:
                for sent in split_sents(line):
                    lat, bare = diction_leftovers(speak(sent))
                    if a.diction == 'plain': bare = []   # plain Hebrew is unvocalized by design
                    for w in lat: left.setdefault(('latin', w), set()).add(s0['id'])
                    for w in bare: left.setdefault(('bare', w), set()).add(s0['id'])
        if left:
            print('Diction check: words a Hebrew voice would not read with niqqud / Hebrew pronunciation:')
            for (kind, w), ids in sorted(left.items()):
                print(f'  {"Latin letters (English accent)" if kind == "latin" else "no vowel marks"}: {w}   [{", ".join(sorted(ids))}]')
            if a.check_diction or not a.allow_leftovers:
                sys.exit('Add these to TERMS_HE / ACR_HE / VOC_HE / PRON (or pass --allow-leftovers) before synthesizing.')
        else:
            print('Diction check: ' + ('no word left in English letters (plain Hebrew by design).' if a.diction == 'plain' else 'every word is vocalized Hebrew.'))
            if a.check_diction: return
    use_ssml, pitch, rate = False, 0.0, a.rate
    if a.style:
        S = STYLES[a.style]; ckw = {k: S[k] for k in ('shape', 'rise', 'drop', 'tail_rate', 'comma_break')}
        speak0 = speak; speak = lambda t: contour(speak0(t), **ckw)
        use_ssml, pitch, rate = True, S['pitch'], S['rate']
        global GAP_SENT, GAP_LINE
        GAP_SENT, GAP_LINE = S['gap_sent'], S['gap_line']
    vid = [('language=' + L['sub']) if x == 'language=heb' else x for x in VIDEO]
    out = os.path.join(HERE, {'google': L['out'], 'elevenlabs': L['out'] + '-elevenlabs'}.get(a.backend, 'test-out')
                       + ('-' + os.path.splitext(os.path.basename(a.notes))[0].replace('notes_', '') if a.notes else ''))
    cache = os.path.join(HERE, 'cache'); tmp = os.path.join(out, 'tmp')
    for d in (out, cache, tmp, os.path.join(out, 'clips')): os.makedirs(d, exist_ok=True)
    if a.backend == 'google':
        voice = a.voice or pick_voice(list_voices(L['code'])); print('voice:', voice)
        tts = lambda text: tts_google(text, voice, rate, cache, L['code'], ssml=use_ssml, pitch=pitch)
        engine = 'Google Cloud Text-to-Speech'
    elif a.backend == 'elevenlabs':
        if use_ssml: sys.exit('--style uses SSML, which the ElevenLabs backend does not take.')
        model = a.model or el_pick_model(el_lang)
        voice = a.voice or el_pick_voice(); print('voice:', voice, '| model:', model)
        tts = lambda text: tts_elevenlabs(text, voice, model, cache, el_lang)
        engine = f'ElevenLabs, {model}'
    else:
        voice, tts, engine = 'silent-test', tts_silent, 'silent test'

    only = set(a.only.split(',')) if a.only else None
    main_end = [s['id'] for s in data].index('close')
    built = []
    for n, s in enumerate(data, 1):
        if only and s['id'] not in only: continue
        pcm, subs, dur = build_slide_audio(s, tts, speak)
        if a.page_only:
            built.append((n, s, subs, dur)); continue
        base = os.path.join(tmp, s['id'])
        write_wav(base + '.wav', pcm)
        open(base + '.srt', 'w', encoding='utf-8').write(srt(subs))
        clip = os.path.join(out, 'clips', f'{n:02}-{s["id"]}.mp4')
        open(clip[:-4] + '.vtt', 'w', encoding='utf-8').write(vtt(subs))
        ffmpeg('-loop', '1', '-framerate', '5', '-i', os.path.join(PNG, s['id'] + '.png'), '-i', base + '.wav', '-i', base + '.srt',
               '-map', '0:v', '-map', '1:a', '-map', '2:s', '-t', f'{dur:.3f}', *vid,
               '-metadata', f'title={n}. {HE.get(s["id"], s["id"])}', clip)
        built.append((n, s, subs, dur))
        print(f'{n:02} {s["id"]:14} {dur:6.1f}s  {len(subs)} sentences')
    if only and not a.page_only: return
    manifest = {'voice': voice, 'lang': a.lang, 'note': L['note'].format(voice=voice, engine=engine),
                'date': __import__('datetime').date.today().isoformat(), 'clips': [
        {'n': n, 'id': s['id'], 'he': HE.get(s['id'], s['id']), 'en': s['title'], 'dur': round(dur, 2), 'backup': n > main_end + 1,
         'file': f'clips/{n:02}-{s["id"]}.mp4', 'cues': [[round(x, 2), round(y, 2), txt] for x, y, txt in subs]}
        for n, s, subs, dur in built]}
    page = open(TEMPLATE, encoding='utf-8').read().replace('__MANIFEST__', json.dumps(manifest, ensure_ascii=False).replace('</', '<\\/'))
    if a.lang == 'en':
        page = page.replace('<title>RelayNet Defense Narrated</title>', '<title>RelayNet Defense in English</title>', 1)
    open(os.path.join(out, 'index.html'), 'w', encoding='utf-8').write(page)
    if a.page_only: return
    for name, part in (('defense-talk', [b for b in built if b[0] <= main_end + 1]),
                       ('defense-backup', [b for b in built if b[0] > main_end + 1])):
        if not part: continue   # e.g. notes_talk.json, which ends at 'close'
        # One audio track, one subtitle track, an image list with per-slide durations, and chapters.
        pcm, subs_all, images, chapters, t = bytearray(), [], [], [], 0.0
        for n, s, subs, dur in part:
            pcm += read_pcm(os.path.join(tmp, s['id'] + '.wav'))
            subs_all += [(x + t, y + t, txt) for x, y, txt in subs]
            images.append((os.path.join(PNG, s['id'] + '.png'), dur))
            chapters.append((t, t + dur, f'{n}. {HE.get(s["id"], s["id"])}'))
            t += dur
        write_wav(os.path.join(tmp, name + '.wav'), bytes(pcm))
        open(os.path.join(tmp, name + '.srt'), 'w', encoding='utf-8').write(srt(subs_all))
        with open(os.path.join(tmp, name + '.txt'), 'w') as f:
            for p, d in images: f.write(f"file '{p}'\nduration {d:.3f}\n")
            f.write(f"file '{images[-1][0]}'\n")
        with open(os.path.join(tmp, name + '.meta'), 'w', encoding='utf-8') as f:
            f.write(';FFMETADATA1\ntitle=RelayNet defense\n')
            for x, y, title in chapters:
                f.write(f'[CHAPTER]\nTIMEBASE=1/1000\nSTART={int(x * 1000)}\nEND={int(y * 1000)}\ntitle={title}\n')
        ffmpeg('-f', 'concat', '-safe', '0', '-i', os.path.join(tmp, name + '.txt'), '-i', os.path.join(tmp, name + '.wav'),
               '-i', os.path.join(tmp, name + '.srt'), '-i', os.path.join(tmp, name + '.meta'),
               '-map', '0:v', '-map', '1:a', '-map', '2:s', '-map_metadata', '3', '-map_chapters', '3', '-t', f'{t:.3f}',
               *vid, os.path.join(out, name + '.mp4'))
        mb = os.path.getsize(os.path.join(out, name + '.mp4')) / 1e6
        print(f'{name}: {t / 60:.1f} min, {len(part)} slides, {mb:.1f} MB' + ('  (over 15 MB: too big to publish as one artifact file)' if mb > 15 else ''))

if __name__ == '__main__':
    try:
        main()
    except ELError as e:
        hint = ('\nNo ElevenLabs key reached the API: add a network secret for api.elevenlabs.io (header xi-api-key) '
                'in the environment settings, or set ELEVENLABS_API_KEY.') if e.code in (401, 403) else ''
        sys.exit(str(e) + hint)
