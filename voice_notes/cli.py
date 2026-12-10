"""Command line entry point."""

from __future__ import annotations

import argparse
import time
from datetime import datetime
from pathlib import Path

from . import __version__, audio
from .engine import SAMPLE_RATE, Voice, default_model_dir

LANGUAGES = (
    "en", "ar", "es", "fr", "de", "it", "pt", "pl", "tr", "ru",
    "nl", "cs", "zh-cn", "ja", "hu", "ko", "hi",
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="voice_notes",
        description="Write a voice note in a cloned voice, on this machine.",
    )
    parser.add_argument("--version", action="version", version=f"voice_notes {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    say = subparsers.add_parser("say", help="turn text into a voice note")
    say.add_argument("text", nargs="?", help="what to say; use -f to read it from a file")
    say.add_argument("-f", "--file", help="read the text from a file instead")
    say.add_argument("-v", "--voice", action="append", metavar="NAME_OR_PATH",
                     help="reference recording, repeatable; defaults to the first file in voices/")
    say.add_argument("-o", "--out", help="where to write the note (default out/note-<time>.wav)")
    say.add_argument("-l", "--lang", default="en", help=f"one of {', '.join(LANGUAGES)}")
    say.add_argument("--speed", type=float, default=1.0, help="speaking rate, 0.8 to 1.2 works well")
    say.add_argument("--temperature", type=float, default=0.75, help="sampling temperature")
    say.add_argument("--ogg", action="store_true", help="also write an ogg/opus copy, the format chat apps play as a voice note")
    say.add_argument("--low-memory", action="store_true", help="for machines with 4 GB of RAM or less")
    say.add_argument("--threads", type=int, help="CPU threads to use (default: torch picks)")
    say.add_argument("--model-dir", help="folder holding the XTTS v2 weights")

    voices = subparsers.add_parser("voices", help="list the reference recordings in voices/")
    voices.add_argument("--dir", default="voices")

    setup = subparsers.add_parser("setup", help="download the model weights ahead of time")
    setup.add_argument("--model-dir")

    return parser


def find_voices(values: list[str] | None, folder: str | Path = "voices") -> list[Path]:
    folder = Path(folder)
    if not values:
        found = sorted(p for p in folder.glob("*") if p.suffix.lower() in audio.AUDIO_SUFFIXES) if folder.is_dir() else []
        if not found:
            raise SystemExit(
                f"No reference recording found in {folder}/.\n"
                "Record 6 to 30 seconds of yourself and save it as voices/me.wav, "
                "then run this again."
            )
        return [found[0]]

    resolved = []
    for value in values:
        candidate = Path(value)
        if not candidate.exists():
            for suffix in audio.AUDIO_SUFFIXES:
                alternative = folder / f"{value}{suffix}"
                if alternative.exists():
                    candidate = alternative
                    break
        if not candidate.exists():
            raise SystemExit(f"Reference recording not found: {value}")
        resolved.append(candidate)
    return resolved


def read_text(args) -> str:
    if args.file:
        return Path(args.file).read_text(encoding="utf-8").strip()
    if not args.text:
        raise SystemExit("Nothing to say. Pass the text, or use -f to read it from a file.")
    return args.text.strip()


def default_output() -> Path:
    return Path("out") / f"note-{datetime.now():%Y%m%d-%H%M%S}.wav"


def cmd_say(args) -> int:
    text = read_text(args)
    if not text:
        raise SystemExit("Nothing to say.")
    if args.lang not in LANGUAGES:
        raise SystemExit(f"Unknown language {args.lang!r}. Supported: {', '.join(LANGUAGES)}")

    clips = find_voices(args.voice)
    voice = Voice(model_dir=args.model_dir, low_memory=args.low_memory, threads=args.threads)

    started = time.time()
    voice.condition(clips)
    samples = voice.say(text, language=args.lang, speed=args.speed, temperature=args.temperature)
    output = audio.write(args.out or default_output(), samples, SAMPLE_RATE)

    print(f"wrote {output}  ({audio.duration(samples):.1f}s of audio in {time.time() - started:.1f}s)")
    if args.ogg:
        ogg = audio.to_ogg(output)
        print(f"wrote {ogg}" if ogg else "ffmpeg not found, skipped the ogg copy")
    return 0


def cmd_voices(args) -> int:
    found = [p for p in Path(args.dir).glob("*") if p.suffix.lower() in audio.AUDIO_SUFFIXES] if Path(args.dir).is_dir() else []
    if not found:
        print(f"Nothing in {args.dir}/ yet. Drop a recording there, for example voices/me.wav.")
        return 1
    for path in sorted(found):
        samples, rate = audio.read(path)
        print(f"{path.stem:20s} {audio.duration(samples, rate):5.1f}s  {path}")
    return 0


def cmd_setup(args) -> int:
    directory = Path(args.model_dir) if args.model_dir else default_model_dir()
    print(f"model ready at {directory}")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    handlers = {"say": cmd_say, "voices": cmd_voices, "setup": cmd_setup}
    return handlers[args.command](args)
