"""Subprocess entry for process_cancellable: python -m context_caption.worker SOURCE WORKDIR."""
import json
import os
from pathlib import Path
import sys
import traceback

from .pipeline import Settings, process


def main(source, workdir):
    work = Path(workdir)
    fields = json.loads((work / "settings.json").read_text())
    settings = Settings(**fields, token=os.getenv("HF_TOKEN", ""))

    def report(value, label):
        tmp = work / "progress.tmp"
        tmp.write_text(json.dumps([value, label]))
        os.replace(tmp, work / "progress.json")

    try:
        data = process(Path(source), settings, report, workdir).to_dict()
    except Exception as exc:
        traceback.print_exc()  # Server log only; the UI shows a generic message.
        data = {"error": type(exc).__name__}
    (work / "result.json").write_text(json.dumps(data))


if __name__ == "__main__":
    main(*sys.argv[1:3])
