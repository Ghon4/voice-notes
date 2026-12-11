# voice-notes

Voice notes in your own voice, generated on your own machine. No cloud, no GPU,
no API keys, no per-word bills.

Give it ten seconds of your voice and it will read anything you type, in any of
the seventeen languages the model speaks, on a normal laptop CPU.

## Why

Text is fast to write and slow to read back, and it carries none of your tone.
A voice note does, but you cannot record one with your hands full, in a noisy
place, or at two in the morning. This is the small piece of machinery that lets
an assistant send one for you, in your voice, from your own laptop.

## What it does

- `say` turns text into a WAV file in a voice cloned from a short recording
- keeps as many voices as you want, one file each in `voices/`
- writes an ogg/opus copy for chat apps with `--ogg`
- runs entirely offline after the first download

## Requirements

- Python 3.10 to 3.12
- 4 GB of RAM (8 GB is comfortable), 2.5 GB of disk for the model
- CPU only. No CUDA, no Docker, no account anywhere

## Install on Windows

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

Installing torch from the CPU index keeps the download at a few hundred
megabytes instead of pulling the CUDA build. The first `say` then fetches about
2 GB of model weights into the Hugging Face cache, once.

## Record a reference

Six to thirty seconds of clean speech, one speaker, no music behind it, phone
held closer than usual. Save it as `voices/me.wav`. Any format libsndfile reads
works, so a WhatsApp voice note renamed to `.ogg` is fine.

Longer is allowed. The model only conditions on about half a minute, so a longer
recording is scanned for its densest 25 seconds instead of being cut at the start.

## Use it

```powershell
python -m voice_notes voices
python -m voice_notes say "I will be late, start without me." -v me -o out/late.wav
python -m voice_notes say -f reply.txt -v me -l ar --ogg
```

`-v` takes a name from `voices/` or a path to any recording. Repeat it to
condition on more than one clip:

```powershell
python -m voice_notes say "..." -v me -v studio
```

Long text is split into sentences, generated one by one and joined, so a
paragraph takes a few minutes on a slow CPU. Everything is written as 24 kHz
mono WAV.

## On a small machine

`--low-memory` builds the model on a placeholder device and maps the weights
straight from disk, which keeps peak memory near 1.8 GB instead of spiking past
4 GB. First inference is slower; nothing else changes.

```powershell
python -m voice_notes say "..." -v me --low-memory
```


## Egyptian Arabic, without a GPU

XTTS reads Arabic as Modern Standard Arabic, and an Egyptian ear hears that immediately. For
Egyptian there is a better base: VoxCPM2 with the BA engine around it, which handles Egyptian
numbers, loanwords and reference transcripts. It needs a CUDA GPU, so `colab/voice_note_egyptian_colab.ipynb`
runs it on a free Colab T4 with nothing installed and no card. Same idea, different engine, and the
notebook says plainly when the free machine cannot do something.

## A trained voice, Egyptian Arabic, on a free GPU

Zero-shot is not the only route. `colab/train_voice_colab.ipynb` trains a small
RVC model on my own recordings instead: it learns the timbre from 75 clips of my
voice, then converts an Egyptian Arabic line (spoken by `edge-tts
ar-EG-ShakirNeural`) into that timbre. Egyptian pronunciation comes from the
text-to-speech side, the voice itself comes from the trained model.

What it asks for: a free Colab T4 GPU and permission to write one folder in
Drive, `MyDrive/voice-notes-output/`. That folder is the entire Drive footprint.
You pick `dataset.zip` from your own computer in a file dialog, and at the end
four files land in that folder: `my_voice.wav`, `mohamed.pth`, `mohamed.index`
and `config.json`.

Applio, the training engine, is pinned to commit `804d9305` (2026-12-06) and
fetched at that commit, so the code that runs is the code that was tested.

The honest limits: a Colab runtime is wiped when it ends, so a dropped session
means starting the run again from the top; the Drive folder is what survives.
Training is 200 epochs on a T4, roughly 25 minutes on 75 clips of a few seconds
each. The cell prints every step, and the whole job is one cell.

## Languages

`en ar es fr de it pt pl tr ru nl cs zh-cn ja hu ko hi`, chosen with `-l`.

## How it works

The voice is XTTS v2, a zero-shot model: it reads a reference clip, turns it
into speaker latents, and conditions a text-to-mel transformer on them. A
HiFi-GAN decoder turns the mel spectrogram into audio. No training step, no
fine-tuning, no per-voice model files. Ten seconds of audio is the whole setup.

`voice_notes/audio.py` trims silence and levels the reference before it reaches
the model, because a clip that starts with half a second of room tone teaches
the model to hiss.

## Tests

```powershell
pip install -r requirements-dev.txt
python -m pytest
```

The tests cover the audio helpers and the command line; loading the model is not
part of the test run.

## Limits

- The output is only as good as the reference. A clip with echo or background
  voices gives an echoey, muddled clone.
- It copies timbre and accent, not your phrasing, your pauses or your humour.
  Long notes still sound read aloud rather than spoken.
- Numbers and mixed Arabic/English text are the weakest part, as with most
  models of this kind.
- This is a voice, not a likeness. Do not use it to make people think you said
  something you did not say.

## License

The code is MIT. The XTTS v2 weights are released under the Coqui Public Model
License, which allows personal and non-commercial use; check it before shipping
this in a paid product.
