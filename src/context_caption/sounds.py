"""Non-speech sound cues ("[laughter]", "[applause]", "♪ music ♪") for captions.

Speech recognition transcribes words and drops everything else, but subtitles for Deaf and
hard-of-hearing viewers conventionally describe meaningful sounds too. An AudioSet classifier
(Audio Spectrogram Transformer, 527 labels) scores overlapping windows of the recording; a curated
subset of labels is mapped to caption cue words, and consecutive windows with the same cue are merged
into one timed event.

Scores are independent per label (sigmoid), so speech and laughter can both be present in one window.
Events are model estimates: they are shown as a separate, editable cue and never alter the transcript.
"""
import numpy as np

from .schema import SoundEvent

MODEL = "MIT/ast-finetuned-audioset-10-10-0.4593"
WINDOW = 3.0   # seconds of audio per classification
HOP = 1.0      # seconds between window starts; event boundaries have this resolution
THRESHOLD = 0.25
CLIP = 10.24   # seconds the model was trained on; shorter windows are tiled to this length

# AudioSet display label -> caption cue. Several labels may share a cue (all laughter variants).
# Speech, conversation and other voice labels are excluded: captions already carry speech.
CUES = {
    "Laughter": "laughter", "Giggle": "laughter", "Chuckle, chortle": "laughter",
    "Belly laugh": "laughter", "Snicker": "laughter", "Baby laughter": "laughter",
    "Applause": "applause", "Clapping": "applause", "Cheering": "cheering",
    "Music": "music", "Singing": "singing",
    "Cough": "coughing", "Sneeze": "sneezing", "Throat clearing": "throat clearing",
    "Crying, sobbing": "crying", "Baby cry, infant cry": "baby crying", "Sigh": "sighs",
    "Gasp": "gasps", "Screaming": "screaming", "Whistling": "whistling",
    "Knock": "knocking", "Door": "door", "Slam": "door slams",
    "Telephone bell ringing": "phone ringing", "Ringtone": "phone ringing",
    "Alarm": "alarm", "Alarm clock": "alarm", "Fire alarm": "alarm", "Car alarm": "alarm", "Smoke detector, smoke alarm": "alarm", "Siren": "siren",
    "Doorbell": "doorbell", "Ding-dong": "doorbell",
    "Bark": "dog barking", "Dog": "dog barking", "Meow": "cat meowing",
    "Walk, footsteps": "footsteps", "Typing": "typing", "Computer keyboard": "typing",
    "Shatter": "glass shatters", "Glass": "glass clinks",
    "Vehicle horn, car horn, honking": "car horn", "Thunder": "thunder", "Rain": "rain",
    "Gunshot, gunfire": "gunshot", "Explosion": "explosion", "Beep, bleep": "beeping",
}
# Background music under speech is common and scores high; require more evidence for it.
CUE_THRESHOLD = {"music": 0.5}
# Ringing sounds are easily confused with each other; report only the strongest one per window.
EXCLUSIVE = [{"phone ringing", "alarm", "doorbell", "beeping"}]


def cue_text(label):
    """Subtitle convention: music in note symbols, every other sound in brackets."""
    return "♪ music ♪" if label == "music" else f"[{label}]"


def windows(duration, window=WINDOW, hop=HOP):
    """Window start times covering the whole recording (the last window may be shorter)."""
    if duration <= 0:
        return []
    starts = list(np.arange(0.0, max(duration - window, 0.0) + 1e-9, hop))
    if starts[-1] + window < duration - 1e-9:
        starts.append(max(duration - window, 0.0))
    return [round(float(s), 3) for s in starts]


def merge_events(starts, scores, duration, window=WINDOW, hop=HOP, threshold=THRESHOLD):
    """Window scores ({audioset label: probability}) -> list[SoundEvent].

    Labels sharing a cue are combined as independent evidence (noisy OR: 1 - prod(1 - p)), so
    "Chuckle" 0.2 and "Laughter" 0.2 give laughter 0.36. A window reports each cue that passes its
    threshold. Its evidence is assigned to its central hop-wide span, so overlapping windows do not
    stretch events; runs of consecutive windows with the same cue become one event scored by its
    highest probability.
    """
    per_window = []
    for window_scores in scores:
        missing = {}
        for label, score in window_scores.items():
            cue = CUES.get(label)
            if cue:
                missing[cue] = missing.get(cue, 1.0) * (1.0 - float(score))
        cues = {cue: 1.0 - m for cue, m in missing.items()
                if 1.0 - m >= CUE_THRESHOLD.get(cue, threshold)}
        for group in EXCLUSIVE:
            present = [cue for cue in cues if cue in group]
            for cue in sorted(present, key=cues.get)[:-1]:
                del cues[cue]
        per_window.append(cues)
    events, open_runs = [], {}
    margin = (window - hop) / 2
    for i, (start, cues) in enumerate(zip(starts, per_window)):
        span_start = 0.0 if i == 0 else start + margin
        span_end = duration if i == len(starts) - 1 else min(start + margin + hop, duration)
        for cue in list(open_runs):
            if cue not in cues:
                events.append(open_runs.pop(cue))
        for cue, score in cues.items():
            if cue in open_runs:
                run = open_runs[cue]
                run.end, run.score = span_end, max(run.score, score)
            elif span_end > span_start:
                open_runs[cue] = SoundEvent(round(span_start, 3), round(span_end, 3), cue, score)
    events.extend(open_runs.values())
    events = _merge_exclusive(sorted(events, key=lambda e: e.start), hop)
    for event in events:
        event.start, event.end = round(event.start, 3), round(event.end, 3)
        event.score = round(event.score, 3)
    return sorted(events, key=lambda e: (e.start, e.label))


def _merge_exclusive(events, gap):
    """Touching events from one exclusive group (alarm, then phone ringing) become one event
    labelled with the stronger cue, rather than a flicker between two labels."""
    out = []
    for event in events:
        group = next((g for g in EXCLUSIVE if event.label in g), None)
        prev = next((e for e in reversed(out) if group and e.label in group
                     and event.start - e.end <= gap), None)
        if prev is None:
            out.append(event)
            continue
        if event.score > prev.score:
            prev.label = event.label
        prev.start, prev.end = min(prev.start, event.start), max(prev.end, event.end)
        prev.score = max(prev.score, event.score)
    return out


def load_classifier(device="cpu", batch_size=8):
    """Returns classify(list of 16 kHz float arrays) -> list of {audioset label: probability}."""
    import torch
    from transformers import ASTForAudioClassification, AutoFeatureExtractor

    extractor = AutoFeatureExtractor.from_pretrained(MODEL)
    model = ASTForAudioClassification.from_pretrained(MODEL).to(device).eval()
    labels = model.config.id2label
    keep = [i for i, name in labels.items() if name in CUES]

    def classify(clips):
        # The model expects 10.24 s clips; zero padding a short window dilutes its scores, so
        # the window is repeated to fill the clip instead.
        size = int(CLIP * 16000)
        clips = [np.tile(c, -(-size // len(c)))[:size] if len(c) else np.zeros(size, np.float32)
                 for c in clips]
        out = []
        for i in range(0, len(clips), batch_size):
            batch = extractor(clips[i:i + batch_size], sampling_rate=16000, return_tensors="pt")
            with torch.inference_mode():
                probs = model(**{k: v.to(device) for k, v in batch.items()}).logits.sigmoid()
            for row in probs.cpu().numpy():
                out.append({labels[k]: float(row[k]) for k in keep})
        return out

    return classify


def detect_sound_events(samples, rate, classify, window=WINDOW, hop=HOP, threshold=THRESHOLD):
    if rate != 16000:
        raise ValueError("Sound detection expects 16 kHz audio.")
    duration = len(samples) / rate
    starts = windows(duration, window, hop)
    clips = [samples[int(s * rate):int((s + window) * rate)] for s in starts]
    return merge_events(starts, classify(clips), duration, window, hop, threshold)
