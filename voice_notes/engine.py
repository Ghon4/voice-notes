"""XTTS v2 on the CPU: load the model once, then speak any text in a cloned voice."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import numpy as np
import torch

from . import audio

MODEL_REPO = "coqui/XTTS-v2"
SAMPLE_RATE = 24000


def route_audio_io_through_soundfile() -> None:
    """Send torchaudio's file I/O to soundfile.

    torchaudio 2.9 and later decode through torchcodec, whose native libraries
    are the usual reason a fresh install fails on Windows. libsndfile reads the
    same formats and ships with the soundfile wheel.
    """
    import soundfile as sf
    import torchaudio

    def load(path, **_):
        data, rate = sf.read(str(path), dtype="float32", always_2d=True)
        return torch.from_numpy(data.T.copy()), rate

    def save(path, wav, rate, **_):
        array = wav.detach().cpu().numpy() if hasattr(wav, "detach") else np.asarray(wav)
        sf.write(str(path), array.T if array.ndim == 2 else array, int(rate))

    torchaudio.load = load
    torchaudio.save = save


def default_model_dir() -> Path:
    local = os.environ.get("XTTS_MODEL_DIR")
    if local:
        return Path(local)
    from huggingface_hub import constants, snapshot_download

    cached = Path(constants.HF_HUB_CACHE) / "models--coqui--XTTS-v2"
    if not cached.exists():
        print("fetching the XTTS v2 weights, about 2 GB the first time")
    return Path(snapshot_download(MODEL_REPO))


def _load_standard(model_dir: Path):
    from TTS.api import TTS

    api = TTS(
        model_path=str(model_dir / "model.pth"),
        config_path=str(model_dir / "config.json"),
        gpu=False,
        progress_bar=False,
    )
    return api.synthesizer.tts_model


def _load_low_memory(model_dir: Path):
    """Build the model on the meta device and map the weights from disk.

    A normal load keeps two copies of the weights in memory at once (about 4 GB
    for this model). This path never holds more than the file mapping, so it runs
    on machines with 4 GB of RAM, at the cost of slower first inference.
    """
    import torchaudio.functional as functional
    from TTS.tts.configs.xtts_config import XttsConfig
    from TTS.tts.layers.xtts.tokenizer import VoiceBpeTokenizer
    from TTS.tts.models.xtts import Xtts

    original = functional.melscale_fbanks

    def on_cpu(*args, **kwargs):
        with torch.device("cpu"):
            return original(*args, **kwargs)

    functional.melscale_fbanks = on_cpu
    try:
        config = XttsConfig()
        config.load_json(str(model_dir / "config.json"))
        with torch.device("meta"):
            model = Xtts.init_from_config(config)
    finally:
        functional.melscale_fbanks = original

    state = torch.load(str(model_dir / "model.pth"), map_location="cpu", mmap=True, weights_only=False)
    model.load_state_dict(state["model"], strict=True, assign=True)

    # load_checkpoint() normally fills these in; the meta build skips that step.
    model.tokenizer = VoiceBpeTokenizer(vocab_file=str(model_dir / "vocab.json"))
    model.args.gpt_number_text_tokens = model.tokenizer.get_number_tokens()
    model.args.gpt_start_text_token = model.tokenizer.tokenizer.token_to_id("[START]")
    model.args.gpt_stop_text_token = model.tokenizer.tokenizer.token_to_id("[STOP]")
    return model


class Voice:
    """A loaded model plus the voice it was conditioned on."""

    def __init__(self, model_dir: str | Path | None = None, low_memory: bool = False, threads: int | None = None):
        self.model_dir = Path(model_dir) if model_dir else None
        self.low_memory = low_memory
        if threads:
            torch.set_num_threads(int(threads))
        self._model = None
        self._voice = None

    @property
    def model(self):
        if self._model is None:
            route_audio_io_through_soundfile()
            directory = self.model_dir or default_model_dir()
            loader = _load_low_memory if self.low_memory else _load_standard
            try:
                model = loader(directory)
            except RuntimeError as error:
                message = str(error).lower()
                if "alloc" in message or "memory" in message:
                    raise RuntimeError("Not enough RAM to load the model. Run again with --low-memory.") from error
                raise
            model.eval()
            self._model = model
        return self._model

    def condition(self, clips: list[str | Path]):
        """Build the speaker latents from one or more reference recordings."""
        with tempfile.TemporaryDirectory() as temporary:
            prepared = []
            for index, clip in enumerate(clips):
                target = Path(temporary) / f"ref{index}.wav"
                audio.prepare_reference(clip, target)
                prepared.append(str(target))
            with torch.inference_mode():
                self._voice = self.model.get_conditioning_latents(audio_path=prepared)
        return self._voice

    def say(
        self,
        text: str,
        language: str = "en",
        speed: float = 1.0,
        temperature: float = 0.75,
        top_p: float = 0.85,
    ) -> np.ndarray:
        if self._voice is None:
            raise RuntimeError("condition() first: the model needs a reference recording")
        gpt_cond_latent, speaker_embedding = self._voice
        with torch.inference_mode():
            result = self.model.inference(
                text,
                language,
                gpt_cond_latent,
                speaker_embedding,
                temperature=temperature,
                length_penalty=1.0,
                repetition_penalty=5.0,
                top_k=50,
                top_p=top_p,
                speed=speed,
                enable_text_splitting=True,
            )
        return np.asarray(result["wav"], dtype=np.float32)
