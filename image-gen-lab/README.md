# InferenceBridge Image Generation Lab

This folder is the reproducible quality and compatibility lab for
InferenceBridge's local image runtime.

The current RTX 3090 bundle is Qwen-Image 2.1 with:

- an Unsloth Dynamic 2.0 Q4_K_M diffusion transformer;
- an Unsloth Qwen3-VL-8B UD-Q4_K_XL text encoder;
- the Qwen-Image 2.1 BF16 VAE (older Qwen Image VAEs are incompatible);
- an F16 vision projector for instruction-based reference editing;
- a pinned Qwen-Image 2.1-capable CUDA build of `stable-diffusion.cpp`.

Every downloaded file has a pinned repository revision, byte size and SHA-256
checksum in `config/manifest.json`. Downloads resume after interruption.

## Commands

Run these from the InferenceBridge repository root:

```powershell
python image-gen-lab/lab.py validate
python image-gen-lab/lab.py install-runtime
python image-gen-lab/lab.py download-models --bundle qwen-image-2.1-q4-k-m-quality
python image-gen-lab/lab.py doctor --bundle qwen-image-2.1-q4-k-m-quality
python image-gen-lab/lab.py generate --profile smoke --prompt-id surfboard-cat
python image-gen-lab/lab.py generate --profile quality-1024 --prompt-id surfboard-cat
python image-gen-lab/lab.py benchmark --profile quality-1024 --suite quality-core
python image-gen-lab/lab.py reanalyze
python image-gen-lab/lab.py report
python -m unittest discover -s image-gen-lab/tests -v
```

Use `--dry-run` with `generate` or `benchmark` to inspect the exact native
runner arguments without loading a model.

## Storage

The complete 2.1 bundle is approximately 10.4 GB, plus the CUDA runtime and
generated results.

Downloaded components live under `artifacts/` and generated images, logs and
GPU telemetry live under `results/`. Both directories are deliberately ignored
by Git.

## Quality policy

- Dynamic 2.0 Q4_K_M is the tested speed/quality default for the 7B denoiser.
- The Dynamic 2.0 UD-Q4_K_XL encoder is used instead of uniform Q4_K_M.
- The dedicated Qwen-Image 2.1 VAE is always used.
- Final-quality profiles do not use TAESD.
- Generation failures are reported; profiles are never silently downgraded.
- The model, prompt, seed, settings and component checksums are stored beside
  every output image.

The `smoke` profile checks compatibility at low cost. `quality-1024` is the
normal 20-step quality gate. `quality-native-square` uses Qwen-Image 2.1's
2048 x 2048 native square size at 40 steps and is intentionally more demanding.

See `reports/ASSESSMENT.md` for the historical Qwen-Image-2512 RTX 3090
acceptance evidence; new Qwen-Image 2.1 measurements should be recorded as a
separate report rather than overwriting that baseline.
