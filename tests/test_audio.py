import numpy as np
import soundfile as sf

from voice_notes import audio


def test_write_and_read_roundtrip(tmp_path):
    samples = np.linspace(-0.5, 0.5, 2400, dtype=np.float32)
    path = audio.write(tmp_path / "note.wav", samples)
    again, rate = audio.read(path)
    assert rate == audio.SAMPLE_RATE
    assert again.shape == samples.shape
    assert np.allclose(again, samples, atol=1e-4)


def test_stereo_input_is_mixed_down(tmp_path):
    left = np.full(1000, 0.4, dtype=np.float32)
    right = np.full(1000, -0.2, dtype=np.float32)
    path = tmp_path / "stereo.wav"
    sf.write(str(path), np.stack([left, right], axis=1), 24000)
    samples, _ = audio.read(path)
    assert samples.ndim == 1
    assert np.allclose(samples, 0.1, atol=1e-4)


def test_trim_silence_keeps_the_speech():
    speech = np.zeros(24000, dtype=np.float32)
    speech[8000:16000] = 0.3
    trimmed = audio.trim_silence(speech)
    assert 11500 < len(trimmed) < 12200


def test_trim_silence_leaves_silence_alone():
    silent = np.zeros(1000, dtype=np.float32)
    assert len(audio.trim_silence(silent)) == 1000


def test_normalize_hits_the_peak():
    samples = np.array([0.0, 0.1, -0.2], dtype=np.float32)
    assert np.isclose(np.max(np.abs(audio.normalize(samples))), 0.9, atol=1e-6)


def test_prepare_reference_keeps_the_source_rate(tmp_path):
    path = tmp_path / "ref.wav"
    sf.write(str(path), np.zeros(4800, dtype=np.float32) + 0.05, 44100)
    target = audio.prepare_reference(path, tmp_path / "clean.wav")
    _, rate = audio.read(target)
    assert rate == 44100


def test_duration():
    assert audio.duration(np.zeros(12000, dtype=np.float32)) == 0.5


def test_select_window_finds_the_speech():
    rate = 24000
    samples = np.zeros(rate * 60, dtype=np.float32)
    samples[rate * 40 : rate * 45] = 0.4
    picked = audio.select_window(samples, rate, seconds=10)
    assert len(picked) == rate * 10
    assert np.max(np.abs(picked)) > 0.3


def test_select_window_leaves_short_clips_alone():
    samples = np.zeros(24000, dtype=np.float32)
    assert len(audio.select_window(samples, 24000, seconds=25)) == 24000
