import numpy as np
import pytest

from voice_notes import audio
from voice_notes.cli import build_parser, find_voices, read_text


@pytest.fixture
def voices(tmp_path):
    for name in ("b.wav", "a.wav"):
        audio.write(tmp_path / name, np.zeros(2400, dtype=np.float32))
    return tmp_path


def test_find_voices_defaults_to_the_first_file(voices):
    assert find_voices(None, voices)[0].name == "a.wav"


def test_find_voices_accepts_a_bare_name(voices):
    assert find_voices(["b"], voices)[0].name == "b.wav"


def test_find_voices_accepts_a_path(voices):
    assert find_voices([str(voices / "b.wav")], voices)[0].name == "b.wav"


def test_find_voices_explains_what_is_missing(tmp_path):
    with pytest.raises(SystemExit) as error:
        find_voices(None, tmp_path)
    assert "voices/me.wav" in str(error.value)


def test_unknown_voice_is_an_error(voices):
    with pytest.raises(SystemExit):
        find_voices(["nobody"], voices)


def test_text_can_come_from_a_file(tmp_path):
    script = tmp_path / "line.txt"
    script.write_text("hello there\n", encoding="utf-8")
    args = build_parser().parse_args(["say", "-f", str(script)])
    assert read_text(args) == "hello there"


def test_say_requires_text():
    args = build_parser().parse_args(["say"])
    with pytest.raises(SystemExit):
        read_text(args)


def test_voice_flag_repeats():
    args = build_parser().parse_args(["say", "hi", "-v", "me", "-v", "work"])
    assert args.voice == ["me", "work"]
