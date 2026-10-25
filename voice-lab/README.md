# Local voice lab

This is an isolated CPU-only certification harness for Qwen3-ASR 1.7B and
Qwen3-TTS 1.7B GGUFs. It uses IB's bundled llama.cpp binaries but does not
change IB settings, start an API listener, record a microphone, or touch the
loaded chat model/GPU. Model downloads are pinned to exact Hugging Face
revisions and checked against published LFS SHA-256 digests. Downloaded
weights and generated audio stay under ignored `artifacts/`.

```powershell
python voice-lab/probe.py validate
python voice-lab/probe.py download --component tts
python voice-lab/probe.py tts-smoke
python voice-lab/probe.py download --component asr
python voice-lab/probe.py roundtrip
```

A successful WAV/header check is only a runtime smoke test. Listen to the
audio, inspect the transcript, and test silence, noise, accent/technical
terms, interruption, and repeated runs before exposing voice controls in IB.
The fixed English round trip checks the intended sentence automatically.
It writes `artifacts/results/tts-smoke.wav` and a clean
`artifacts/results/asr-smoke.txt`; diagnostic logs stay alongside them.
