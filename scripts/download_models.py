"""Pre-download model weights so the first captioning run works without waiting or internet."""
import argparse
import os

from context_caption.env import load_env

EMOTION_MODEL = "j-hartmann/emotion-english-distilroberta-base"
DIARIZATION_MODEL = "pyannote/speaker-diarization-community-1"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=["tiny", "base"],
                        help="Whisper sizes to fetch (default: tiny base)")
    args = parser.parse_args()
    load_env()

    import whisperx
    from transformers import pipeline

    for size in args.models:
        print(f"Whisper {size} + Silero VAD")
        whisperx.load_model(size, "cpu", compute_type="int8", vad_method="silero")
    print("English word-alignment model (wav2vec2)")
    whisperx.load_align_model(language_code="en", device="cpu")
    print("English text-emotion model")
    pipeline("text-classification", model=EMOTION_MODEL, device=-1)

    if os.getenv("HF_TOKEN"):
        from whisperx.diarize import DiarizationPipeline
        print("Speaker diarization model (pyannote)")
        DiarizationPipeline(model_name=DIARIZATION_MODEL, token=os.environ["HF_TOKEN"], device="cpu")
    else:
        print(f"Skipped {DIARIZATION_MODEL}: gated. It downloads on first run after you enter "
              "your Hugging Face token, or rerun this script with HF_TOKEN set.")
    print("Models ready.")


if __name__ == "__main__":
    main()
