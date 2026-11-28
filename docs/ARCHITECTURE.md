# Architecture and proposal coverage

The prototype follows the seven-step workflow in the supplied COSC-5926 proposal.

| Proposal step | Implementation | Review evidence |
| --- | --- | --- |
| Upload/preprocessing | `media.normalize_audio` converts to 16 kHz mono PCM; bounded file size/duration | FFmpeg integration tests |
| Speech transcription | `pipeline.process` loads WhisperX and transcribes in batches | Adapter contract test; real-model run on the synthetic test video (VALIDATION.md) |
| Speaker diarization | WhisperX `DiarizationPipeline` wraps pyannote community-1 | Adapter test; synthetic-video DER recorded; real-conversation quality pending |
| Word/speaker alignment | Forced alignment followed by `assign_word_speakers`; cues split by word speaker | Core speaker-turn and untimed-word tests |
| Optional emotion | English DistilRoBERTa classifier run per speaker turn (consecutive same-speaker cues); separate cue metadata; confidence threshold | Optional branch adapter test; ran on real output; quality pending |
| Synchronized display | Streamlit and an embedded HTML player using the same media clock for cues and words | UI flow test; browser end-to-end on real-model output |
| Sound cues | `sounds.detect_sound_events`: AudioSet classifier on 3 s windows, curated label → cue mapping | Merge/threshold/edit/export tests; real runs on two test recordings with inserted sounds (VALIDATION.md) |
| Subtitle export | Speaker-prefixed SRT, styled VTT, and JSON for reopening | Serialization, escaping, and CLI export tests |

## Data flow

1. The browser sends an uploaded recording to the local Streamlit process.
2. A temporary file is passed to FFmpeg; only its normalized waveform enters the ML pipeline.
3. WhisperX produces transcript segments and the detected language.
4. Forced alignment produces word times and optional alignment confidence scores.
5. pyannote clusters speaker turns; WhisperX assigns speakers by temporal overlap.
6. The cue builder groups contiguous words, splitting at speaker changes and length targets.
7. The optional emotion model classifies each speaker turn (consecutive cues by one speaker) and copies
   the label to that turn's cues in separate fields; it never rewrites transcript text.
8. The project is stored in session memory. Edits are applied to a deep copy and validated atomically.
9. Exports serialize reviewed cues. JSON additionally retains original words and original caption text.

## Deliberate decisions

**UNKNOWN labels:** no nearest-speaker filling is enabled. When evidence is absent, the interface
shows UNKNOWN rather than presenting a guessed identity as established.

**Original alignment:** edits do not attempt to estimate new word timestamps. Word highlighting is
disabled after text/time edits; the old alignment remains an inspectable record.

**Emotion:** a text classifier is an approximation of sentiment expressed in words. It cannot reliably
infer sarcasm, intonation, or feelings. It is English-only and optional; its failure does not discard captions. Cues show an emoji beside the
label word (`schema.emotion_label`), never instead of it, because screen readers and some subtitle
renderers do not convey emoji reliably; JSON stores only the plain label.

**Voice activity detection:** WhisperX runs pyannote VAD, whose weights ship in the WhisperX wheel.
Silero VAD is downloaded from GitHub through `torch.hub` at run time, which fails offline or behind
restrictive proxies.

**Sound cues:** speech recognition drops non-speech sounds, so a separate AudioSet classifier
(MIT/ast-finetuned-audioset-10-10-0.4593, 527 labels) scores 3 s windows every 1 s. The model expects
10.24 s clips, so each window is repeated to fill one rather than zero-padded, which diluted its scores.
A curated subset of labels maps to subtitle words (Chuckle, Giggle and Laughter all become "laughter");
labels sharing a cue are combined as independent evidence (noisy OR), music needs 0.5 instead of 0.25
because it often sits under speech, and ringing sounds (phone, alarm, doorbell, beeps) report only the
strongest. Each window's evidence covers its central second, and runs become events. Events live in
`Project.sound_events`, separate from captions; they never change the transcript, can be edited in the
app, and are drawn in italics above the speech and exported as their own SRT/VTT cues.

**Loudness-scaled words:** each aligned word's level is the RMS of the normalized 16 kHz waveform over its
span, in dBFS. That is a property of the recording, not sound pressure at the speaker: microphone distance
and gain shift every level, and overlapping speech is measured together. Sizes are therefore relative to
the recording's median word level (+0.035 em per dB, clamped to 0.75–1.45 em) instead of fixed thresholds,
the effect can be switched off, and levels for older projects are measured when their media is attached.

**Resource use:** ASR and alignment models are released before the next heavy stage. CPU defaults to int8,
CUDA to float16. Models are loaded per run rather than globally cached with a user's access token.

**Captions on the video:** for video media the player wraps the `<video>` in a stage sized to the
picture and draws the active cues over its lower part (at least 62 px up, clear of the browser's control
bar), in white on a dark translucent box, with text sized to the picture width. The browser's own
fullscreen shows only the bare `<video>`, so its button is hidden (`controlsList="nofullscreen"`) and a
"Fullscreen with captions" button fullscreens the stage instead, re-anchoring captions to the picture if
the screen letterboxes it. Captions stay in the page rather than being burned into the file, so they
can be edited, renamed, resized by loudness, and turned off; SRT/VTT exports cover other players.

**Playback:** a single HTML media element drives all active cues, including simultaneous cues. While
playing, highlighting follows animation frames rather than `timeupdate` (about every 250 ms), so short
words are not skipped; the caption DOM is rebuilt only when the active cue or word changes. Labels
accompany colors, keyboard-accessible seek buttons jump to cue starts, and gaps clear captions.
All transcript and speaker strings are inserted using DOM `textContent`; embedded JSON escapes HTML
script delimiters. VTT text also escapes markup.

## Deferred production work

Background jobs/cancellation; model dependency locks for each supported platform; streaming and long-file
chunking; durable project database; authentication; real speech benchmark evaluation; accessible usability
study; overlapping-speaker presentation research; timestamp re-alignment after edits; and scalable media
serving instead of base64 embedding. None is claimed as implemented.
