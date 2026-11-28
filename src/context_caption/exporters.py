"""Portable subtitle exports use text speaker names; VTT also includes color classes."""
import html
import json
import textwrap

from .schema import emotion_label
from .sounds import cue_text


def timestamp(seconds, separator="."):
    milliseconds = round(seconds * 1000)
    hours, remainder = divmod(milliseconds, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    secs, millis = divmod(remainder, 1000)
    return f"{hours:02}:{minutes:02}:{secs:02}{separator}{millis:03}"


def subtitle_text(caption, project, emotions=False):
    name = " ".join(project.speakers[caption.speaker].split())
    emotion = f" [{emotion_label(caption.emotion)}]" if emotions and caption.emotion else ""
    text = " ".join(caption.text.split())
    return f"{name}{emotion}: {text}"


def timeline(project, sounds=True):
    """Captions and (optionally) sound cues in display order, as (start, end, item) tuples."""
    items = [(c.start, 0, c.id, c) for c in project.captions]
    if sounds:
        items += [(e.start, 1, i, e) for i, e in enumerate(project.sound_events)]
    return [item[3] for item in sorted(items, key=lambda item: item[:3])]


def is_caption(item):
    return hasattr(item, "speaker")


def to_srt(project, emotions=False, sounds=True):
    blocks = []
    for i, item in enumerate(timeline(project, sounds), 1):
        line = subtitle_text(item, project, emotions) if is_caption(item) else cue_text(item.label)
        text = "\n".join(textwrap.wrap(line, 60))
        blocks.append(f"{i}\n{timestamp(item.start, ',')} --> {timestamp(item.end, ',')}\n{text}")
    return "\n\n".join(blocks) + ("\n" if blocks else "")


def to_vtt(project, emotions=False, sounds=True):
    classes = {key: f"speaker{i}" for i, key in enumerate(project.speakers)}
    colors = project.colors()
    styles = "\n".join(
        f"::cue(.{classes[key]}) {{ color: {color}; }}" for key, color in colors.items()
    )
    styles += "\n::cue(.sound) { font-style: italic; }"
    blocks = ["WEBVTT", "STYLE\n" + styles]
    for n, item in enumerate(timeline(project, sounds), 1):
        if is_caption(item):
            ident, css = item.id, classes[item.speaker]
            text = html.escape(subtitle_text(item, project, emotions))
        else:
            ident, css, text = f"sound-{n}", "sound", html.escape(cue_text(item.label))
        blocks.append(
            f"{ident}\n{timestamp(item.start)} --> {timestamp(item.end)}\n<c.{css}>{text}</c>"
        )
    return "\n\n".join(blocks) + "\n"


def to_json(project):
    return json.dumps(project.to_dict(), ensure_ascii=False, indent=2, allow_nan=False)
