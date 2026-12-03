#!/usr/bin/env python3
"""Intelligibility of the narration voices, measured by speech recognition.

Each version of the calibration passage is transcribed by Whisper and compared with the script:
WER (word error rate) and CER (character error rate, more robust for Hebrew). A version the
recognizer understands better has clearer diction. The author's own reading is the human
baseline. Scores are comparable within one language only: Whisper itself is far more accurate
in English than in Hebrew, so an English score below a Hebrew one does not by itself show
clearer diction.

  python3 eval_diction.py [--model medium] [--you path/to/your_reading.json|.wav]
"""
import argparse, json, os, re, subprocess, sys, tempfile
import jiwer, whisper

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import make_videos as mv

HE = ["מה הממסר עושה? הוא מחלק את מה שקיבל במקדם הערוץ, מפעיל את פונקציית הממסר, ומנרמל את ההספק לפני שהוא משדר. היעד מחלק גם הוא במקדם הערוץ, ובוחר את הסימבול הקרוב.",
      "השערה 1 התקיימה, אבל צריך להיות הוגנים לגבי הגודל. ה־AF שמימשתי חלש, כי תחת דעיכה ההספק שלו אינסופי בממוצע. מול AF תקני, היתרון של ה־MLP ב־0 dB הוא רק 0.3 עד 0.7 אחוז.",
      "לסיכום, במשפט אחד: כשיש מודל נכון של הערוץ, הגילוי הקלאסי מנצח, והוא גם זול יותר."]


def english_passage():
    en = {s['id']: s for s in json.load(open(os.path.join(HERE, 'notes_en.json'), encoding='utf-8'))}
    return [en['system']['lines'][1], en['canonical']['lines'][3], en['close']['lines'][0]]


def norm(t, lang):
    t = re.sub('[֑-ׇ]', '', t)                        # vowel marks
    t = t.replace('־', ' ').replace('-', ' ')
    if lang == 'en':
        t = t.lower()
        t = re.sub(r'\bdecibels?\b', 'db', t)
        t = re.sub(r'\b([a-z]) (?=[a-z]\b)', r'\1', t)          # "m l p" -> "mlp"
        t = re.sub(r'\bpercent\b', '%', t).replace(' %', '%')
    t = re.sub(r'[^\w\s.%]', ' ', t)
    t = re.sub(r'(?<!\d)\.|\.(?!\d)', ' ', t)                  # sentence dots, not decimal points
    return re.sub(r'\s+', ' ', t).strip()


def render(paras, voice, code, speak, rate=1.0, pitch=0.0, ssml=False, gap=(0.35, 0.75)):
    cache = os.path.join(HERE, 'cache'); pcm = bytearray(mv.silence(0.5))
    for para in paras:
        ss = mv.split_sents(para)
        for j, s in enumerate(ss):
            pcm += mv.tts_google(speak(s), voice, rate, cache, code, ssml=ssml, pitch=pitch)
            pcm += mv.silence(gap[0] if j < len(ss) - 1 else gap[1])
    p = tempfile.mktemp(suffix='.wav'); mv.write_wav(p, bytes(pcm)); return p


def as_wav(path):
    if path.endswith('.json'):
        import base64
        d = json.load(open(path, encoding='utf-8')); raw = tempfile.mktemp()
        open(raw, 'wb').write(base64.b64decode(d['data'])); path = raw
    out = tempfile.mktemp(suffix='.wav')
    subprocess.run(['ffmpeg', '-loglevel', 'error', '-y', '-i', path, '-ac', '1', '-ar', '16000', out], check=True)
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='medium'); ap.add_argument('--you')
    a = ap.parse_args()
    cache = os.path.join(HERE, 'cache')
    st = mv.STYLES['author']; kw = {k: st[k] for k in ('shape', 'rise', 'drop', 'tail_rate', 'comma_break')}
    runs = []
    if a.you: runs.append(('Your reading (Hebrew)', 'he', HE, as_wav(a.you)))
    runs.append(('Charon, current Hebrew videos', 'he', HE, render(HE, 'he-IL-Chirp3-HD-Charon', 'he-IL', mv.say)))
    runs.append(('WaveNet-B, full niqqud (your pick)', 'he', HE,
                 render(HE, 'he-IL-Wavenet-B', 'he-IL', lambda s: mv.contour(mv.vocalize(s, cache), 'flat'), ssml=True)))
    runs.append(('WaveNet-B, calibrated to you', 'he', HE,
                 render(HE, 'he-IL-Wavenet-B', 'he-IL', lambda s: mv.contour(mv.vocalize(s, cache), **kw),
                        rate=st['rate'], pitch=st['pitch'], ssml=True, gap=(st['gap_sent'], st['gap_line']))))
    EN = english_passage()
    runs.append(('Charon, English videos', 'en', EN, render(EN, 'en-US-Chirp3-HD-Charon', 'en-US', mv.say_en)))
    model = whisper.load_model(a.model)
    out = []
    for name, lang, ref_paras, wav in runs:
        hyp = model.transcribe(wav, language=lang, temperature=0, condition_on_previous_text=False)['text']
        ref = norm(' '.join(ref_paras), lang); h = norm(hyp, lang)
        r = {'version': name, 'lang': lang, 'wer': round(jiwer.wer(ref, h), 3), 'cer': round(jiwer.cer(ref, h), 3), 'heard': hyp.strip()}
        out.append(r); print(json.dumps(r, ensure_ascii=False), flush=True)
    json.dump(out, open(os.path.join(HERE, 'calib', f'diction_{a.model}.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
