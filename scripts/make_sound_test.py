"""Build a test recording with non-speech sounds at known times, for checking sound cues.

The four-voice podcast (examples/podcast_policy.mp4) gets a synthesized music intro and outro and
real recordings of laughter, knocking, a dog, coughing, an alarm, and applause mixed in, some over
speech and some in pauses. Sound clips come from the ESC-50 dataset (Piczak 2015, CC BY-NC 3.0,
https://github.com/karolpiczak/ESC-50); they are downloaded at run time and not stored in this
repository. Writes <out>/sound_test_<set>.wav, .mp4, and _reference.json, whose
sound_events are the inserted sounds (the podcast itself contains none).

    python scripts/make_sound_test.py --set a --out outputs/sounds
    context-caption-eval --reference outputs/sounds/sound_test_a_reference.json --hypothesis ...
"""
import argparse
import json
from pathlib import Path
import subprocess
import urllib.request
import wave

import numpy as np

REPO = Path(__file__).resolve().parents[1]
RATE = 16000
ESC = "https://raw.githubusercontent.com/karolpiczak/ESC-50/master/audio/"
INTRO = 6.0   # seconds of music before the podcast starts
OUTRO = 6.0   # seconds after it ends (music and applause)
# (ESC-50 file, expected cue, start in seconds on the podcast's own timeline, level in dBFS RMS).
# Set "a" was used to choose the window, threshold, and label grouping in sounds.py; set "b" uses
# different clips (and three sound types not in "a") and was only scored afterwards.
CLIPS = {"a": [
    ("1-30039-A-26.wav", "laughter", 21.0, -24),       # after "...about a fifth" (over speech)
    ("1-101336-A-30.wav", "knocking", 33.0, -24),
    ("1-100032-A-0.wav", "dog barking", 52.5, -26),
    ("1-19111-A-24.wav", "coughing", 70.5, -24),
    ("1-13613-A-37.wav", "alarm", 89.0, -28),
], "b": [
    ("1-30043-A-26.wav", "laughter", 16.5, -24),
    ("1-26143-A-21.wav", "sneezing", 37.5, -24),
    ("1-30226-A-0.wav", "dog barking", 57.0, -26),
    ("1-31482-A-42.wav", "siren", 74.0, -28),
    ("1-187207-A-20.wav", "baby crying", 93.0, -28),
]}
APPLAUSE = {"a": "1-104089-A-22.wav", "b": "1-105224-A-22.wav"}


def read_wav(path):
    with wave.open(str(path)) as stream:
        rate, channels = stream.getframerate(), stream.getnchannels()
        data = np.frombuffer(stream.readframes(stream.getnframes()), np.int16).astype(np.float32)
    if channels > 1:
        data = data.reshape(-1, channels).mean(axis=1)
    data /= 32768.0
    if rate != RATE:
        n = int(round(len(data) * RATE / rate))
        data = np.interp(np.linspace(0, len(data) - 1, n), np.arange(len(data)), data)
    return data.astype(np.float32)


def active_span(clip, below_peak_db=30):
    """Start/end (s) of the part of a clip within below_peak_db of its loudest 50 ms frame."""
    frame = RATE // 20
    n = len(clip) // frame
    db = 20 * np.log10(np.sqrt(np.mean(clip[:n * frame].reshape(n, frame) ** 2, axis=1)) + 1e-9)
    loud = np.flatnonzero(db > db.max() - below_peak_db)
    if not len(loud):
        return 0.0, len(clip) / RATE
    return loud[0] * frame / RATE, (loud[-1] + 1) * frame / RATE


def at_level(clip, db):
    rms = np.sqrt(np.mean(clip ** 2)) + 1e-12
    return clip * (10 ** (db / 20) / rms)


def music(seconds, seed=0):
    """A soft piano-like chord progression with a melody, built from decaying harmonics."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * RATE)) / RATE
    out = np.zeros_like(t)
    chords = [[261.6, 329.6, 392.0], [220.0, 261.6, 329.6], [174.6, 220.0, 261.6], [196.0, 246.9, 293.7]]
    beat = 0.5
    for i in range(int(seconds / beat)):
        start = i * beat
        span = (t >= start) & (t < start + 2 * beat)
        local = t[span] - start
        env = np.exp(-3.0 * local) * np.minimum(local / 0.01, 1)
        notes = chords[(i // 4) % 4] if i % 2 == 0 else []
        notes = notes + [chords[(i // 4) % 4][rng.integers(3)] * 2]
        for f in notes:
            for h, a in ((1, 1.0), (2, 0.5), (3, 0.25), (4, 0.12)):
                out[span] += a * env * np.sin(2 * np.pi * f * h * local)
    return out.astype(np.float32)


def fetch(name, cache):
    path = cache / name
    if not path.exists():
        cache.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(ESC + name, path)
    return read_wav(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=REPO / "outputs/sounds")
    parser.add_argument("--set", choices=sorted(CLIPS), default="a", dest="clip_set",
                        help="a: tuning clips; b: held-out clips")
    parser.add_argument("--cache", type=Path, default=REPO / "outputs/esc50")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    source = REPO / "examples/podcast_policy.mp4"
    speech_wav = args.out / "podcast.wav"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(source), "-ac", "1", "-ar", str(RATE),
                    str(speech_wav)], check=True)
    speech = read_wav(speech_wav)
    total = INTRO + len(speech) / RATE + OUTRO
    mix = np.zeros(int(total * RATE), np.float32)
    mix[int(INTRO * RATE):int(INTRO * RATE) + len(speech)] += speech
    events = []

    def place(clip, start, label, db):
        clip = at_level(clip, db)
        i = int(start * RATE)
        clip = clip[:len(mix) - i]
        mix[i:i + len(clip)] += clip
        on, off = active_span(clip)
        events.append({"start": round(start + on, 2), "end": round(start + off, 2), "label": label})

    seed = sorted(CLIPS).index(args.clip_set) * 2
    place(music(INTRO + 1.0, seed), 0.0, "music", -26)
    for name, label, start, db in CLIPS[args.clip_set]:
        place(fetch(name, args.cache), INTRO + start, label, db)
    end = INTRO + len(speech) / RATE
    place(music(OUTRO, seed + 1), end, "music", -30)
    place(fetch(APPLAUSE[args.clip_set], args.cache), end + 0.5, "applause", -24)
    peak = np.abs(mix).max()
    if peak > 0.99:
        mix *= 0.99 / peak
    wav_path = args.out / f"sound_test_{args.clip_set}.wav"
    with wave.open(str(wav_path), "wb") as stream:
        stream.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        stream.writeframes((mix * 32767).astype(np.int16).tobytes())
    # The podcast video, held on its first and last frame for the intro and outro.
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(source), "-i", str(wav_path),
                    "-filter_complex", f"[0:v]tpad=start_mode=clone:start_duration={INTRO}:"
                    f"stop_mode=clone:stop_duration={OUTRO}[v]", "-map", "[v]", "-map", "1:a",
                    "-c:v", "libx264", "-crf", "24", "-c:a", "aac", "-b:a", "128k", "-shortest",
                    str(args.out / f"sound_test_{args.clip_set}.mp4")], check=True)
    # Speech reference: the podcast script, shifted by the intro.
    reference = json.loads((REPO / "examples/podcast_policy_reference.json").read_text(encoding="utf-8"))
    for caption in reference["captions"]:
        caption["start"] = round(caption["start"] + INTRO, 3)
        caption["end"] = round(caption["end"] + INTRO, 3)
        for word in caption.get("words", []):
            if word.get("start") is not None:
                word["start"] = round(word["start"] + INTRO, 3)
                word["end"] = round(word["end"] + INTRO, 3)
    reference["metadata"] = {**reference.get("metadata", {}), "duration": round(total, 3),
                             "note": f"podcast_policy_reference.json shifted by {INTRO} s, plus inserted sounds"}
    reference["sound_events"] = sorted(events, key=lambda e: e["start"])
    out = args.out / f"sound_test_{args.clip_set}_reference.json"
    out.write_text(json.dumps(reference, indent=2), encoding="utf-8")
    for e in reference["sound_events"]:
        print(f"{e['start']:7.2f}-{e['end']:7.2f}  {e['label']}")
    speech_wav.unlink()


if __name__ == "__main__":
    main()
