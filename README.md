# Context Caption

Speaker-aware captioning app for multi-speaker audio and video (COSC-5926).

It uses WhisperX for transcription and word alignment, pyannote for speaker diarization, optional background sound detection, and optional text emotion labels, with a Streamlit interface for playback, editing, and subtitle export (SRT, VTT, JSON).

## Requirements

- Python 3.10 to 3.13
- FFmpeg (`ffmpeg -version`)
- A Hugging Face read token (`HF_TOKEN`) with access to `pyannote/speaker-diarization-community-1` for diarization

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and add your `HF_TOKEN`, or enter it in the sidebar.

For a demo-only install without ML dependencies:

```bash
pip install -e .
```

## Demo video

A 2-minute, 4-speaker panel discussion video is bundled at [`examples/demo_video.mp4`](examples/demo_video.mp4) for testing multi-speaker transcription, speaker diarization, and caption editing in the app or via the CLI.

## Run the app

```bash
streamlit run app.py
```

Open `http://localhost:8501`. You can upload an audio/video file (such as [`examples/demo_video.mp4`](examples/demo_video.mp4)) or click **Load sample project** to try the interface with the bundled pre-captioned sample.

## CLI

```bash
context-caption --input examples/demo_video.mp4 --device cpu --model base --output outputs
```

Optional flags: `--min-speakers`, `--max-speakers`, `--sounds`, `--emotions`, `--language`.

To re-export a saved project JSON:

```bash
context-caption --project examples/demo_project.json --output outputs/demo
```

To score an unedited model output JSON against a manually corrected reference JSON (WER, DER, word-speaker accuracy, word timestamp error, and sound-cue precision/recall/F1):

```bash
context-caption-eval --reference reference.json --hypothesis output.json
```

## Tests

```bash
pip install -e '.[dev]'
ruff check .
python -m unittest discover -s tests -v
```

## References

- Bain, M., Huh, J., Han, T., & Zisserman, A. (2023). WhisperX: Time-Accurate Speech Transcription of Long-Form Audio. *Proc. INTERSPEECH 2023*, 4489–4493. https://doi.org/10.21437/Interspeech.2023-78
- Plaquet, A., & Bredin, H. (2023). Powerset multi-class cross entropy loss for neural speaker diarization. *Proc. INTERSPEECH 2023*.
- Bredin, H. (2023). pyannote.audio 2.1 speaker diarization pipeline: principle, benchmark, and recipe. *Proc. INTERSPEECH 2023*.
- Gong, Y., Chung, Y.-A., & Glass, J. (2021). AST: Audio Spectrogram Transformer. *Proc. INTERSPEECH 2021*, 571–575. https://doi.org/10.21437/Interspeech.2021-698
- Gemmeke, J. F., Ellis, D. P. W., Freedman, D., Jansen, A., Lawrence, W., Moore, R. C., Plakal, M., & Ritter, M. (2017). Audio Set: An ontology and human-labeled dataset for audio events. *Proc. IEEE ICASSP 2017*, 776–780.
- Hartmann, J. (2022). Emotion English DistilRoBERTa-base (`j-hartmann/emotion-english-distilroberta-base`). Hugging Face Model Hub. https://huggingface.co/j-hartmann/emotion-english-distilroberta-base
