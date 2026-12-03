#!/usr/bin/env python3
"""Measure how a person reads the calibration passage, and turn it into narration settings.

  python3 analyze_voice.py <recording.wav|.mp3|.m4a|uploaded .json> [--ref <synthesized passage audio>]

Prints, for the recording (and the reference voice if given): speaking rate, pitch level and range,
pause lengths at commas and at sentence ends, and the pitch rise before a comma and fall at a
sentence end. With --ref it also prints the settings that move the voice towards the reader:
a global pitch offset, a speaking rate, pause lengths, and the rise/fall sizes for contour().
Pauses are found from loudness; a pause of 450 ms or more is taken as a sentence end.
"""
import argparse, base64, json, os, subprocess, sys, tempfile
import numpy as np
import parselmouth

PASSAGE_WORDS = 78          # words in the calibration passage on the recording page
LONG_PAUSE = 0.45           # s: at or above this, a pause is treated as a sentence end


def load(path):
    """Return a 16 kHz mono WAV path for any recording (decoding the page's JSON wrapper if needed)."""
    tmp = tempfile.mkdtemp()
    if path.endswith('.json'):
        d = json.load(open(path, encoding='utf-8'))
        raw = os.path.join(tmp, 'raw')
        open(raw, 'wb').write(base64.b64decode(d['data']))
        path = raw
    out = os.path.join(tmp, 'v.wav')
    subprocess.run(['ffmpeg', '-loglevel', 'error', '-y', '-i', path, '-ac', '1', '-ar', '16000', out], check=True)
    return out


def st(hz, ref=100.0):
    return 12 * np.log2(hz / ref)


def measure(wav):
    snd = parselmouth.Sound(wav)
    dur = snd.get_total_duration()
    inten = snd.to_intensity(time_step=0.01)
    t = inten.xs(); db = inten.values[0]
    thr = np.percentile(db, 95) - 25                      # silence: 25 dB under the loud parts
    voiced = db > thr
    # speech segments and the pauses between them (ignore pauses under 150 ms and the edges)
    segs, start = [], None
    for i, v in enumerate(voiced):
        if v and start is None: start = t[i]
        if not v and start is not None: segs.append([start, t[i]]); start = None
    if start is not None: segs.append([start, t[-1]])
    merged = []
    for s in segs:
        if merged and s[0] - merged[-1][1] < 0.15: merged[-1][1] = s[1]
        else: merged.append(s)
    segs = [s for s in merged if s[1] - s[0] > 0.12]
    pauses = [(segs[k][1], segs[k + 1][0] - segs[k][1]) for k in range(len(segs) - 1)]
    speech = sum(s[1] - s[0] for s in segs)
    pitch = snd.to_pitch_ac(time_step=0.01, pitch_floor=60, pitch_ceiling=400)
    f0 = pitch.selected_array['frequency']; ft = pitch.xs()
    ok = f0 > 0
    med = float(np.median(f0[ok]))
    lo, hi = np.percentile(f0[ok], [10, 90])

    def tail_change(end, before=0.45):
        """Pitch over the last `before` s of a segment, relative to that segment's median, in semitones."""
        seg = next((s for s in segs if abs(s[1] - end) < 1e-6), None)
        m = (ft >= seg[0]) & (ft <= seg[1]) & ok
        tm = (ft >= end - before) & (ft <= end) & ok
        if m.sum() < 10 or tm.sum() < 4: return None
        return float(np.median(st(f0[tm])) - np.median(st(f0[m])))

    ends = [(e, p) for e, p in pauses] + [(segs[-1][1], None)]
    comma = [tail_change(e) for e, p in ends if p is not None and p < LONG_PAUSE]
    final = [tail_change(e) for e, p in ends if p is None or p >= LONG_PAUSE]
    comma = [x for x in comma if x is not None]; final = [x for x in final if x is not None]
    sp = [p for _, p in pauses]
    return {
        'seconds': round(dur, 1), 'speech_seconds': round(speech, 1),
        'words_per_min': round(PASSAGE_WORDS / (segs[-1][1] - segs[0][0]) * 60),
        'articulation_wpm': round(PASSAGE_WORDS / speech * 60),
        'f0_median_hz': round(med, 1), 'f0_range_st': round(float(st(hi) - st(lo)), 1),
        'pause_short_ms': round(1000 * float(np.median([p for p in sp if p < LONG_PAUSE])), 0) if any(p < LONG_PAUSE for p in sp) else None,
        'pause_long_ms': round(1000 * float(np.median([p for p in sp if p >= LONG_PAUSE])), 0) if any(p >= LONG_PAUSE for p in sp) else None,
        'n_pauses': len(sp), 'n_long': int(sum(p >= LONG_PAUSE for p in sp)),
        'rise_before_comma_st': round(float(np.median(comma)), 1) if comma else None,
        'fall_at_end_st': round(float(np.median(final)), 1) if final else None,
    }


def settings(me, ref):
    """Narration settings that move the reference voice towards the reader."""
    clamp = lambda x, a, b: max(a, min(b, x))
    pitch = clamp(st(me['f0_median_hz']) - st(ref['f0_median_hz']), -8, 8)
    rate = clamp(me['articulation_wpm'] / ref['articulation_wpm'], 0.8, 1.2)
    out = {'pitch_offset_st': round(float(pitch), 1), 'speaking_rate': round(float(rate), 2),
           'comma_pause_ms': me['pause_short_ms'], 'sentence_pause_ms': me['pause_long_ms']}
    if me['rise_before_comma_st'] is not None:
        out['rise_st'] = round(clamp(me['rise_before_comma_st'] - (ref['rise_before_comma_st'] or 0), 0, 4), 1)
    if me['fall_at_end_st'] is not None:
        out['drop_st'] = round(clamp(me['fall_at_end_st'] - (ref['fall_at_end_st'] or 0), -5, 0), 1)
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('recording'); ap.add_argument('--ref')
    a = ap.parse_args()
    me = measure(load(a.recording)); print('reader   ', json.dumps(me, ensure_ascii=False))
    if a.ref:
        ref = measure(load(a.ref)); print('reference', json.dumps(ref, ensure_ascii=False))
        print('settings ', json.dumps(settings(me, ref)))
