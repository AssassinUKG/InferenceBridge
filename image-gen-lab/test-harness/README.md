# Image swap certification helper

`ib-image-test-runner.rs` is a deterministic local process used only by the
InferenceBridge recovery certification. It never loads a model or uses the GPU.

The helper can produce a valid PNG or simulate cancellation, timeout, native
crash, invalid output, and an OOM-style process failure. This lets the
certification exercise the real chat unload/restore lifecycle without spending
hours rendering throwaway images.

Build on Windows:

```powershell
rustc -O image-gen-lab/test-harness/ib-image-test-runner.rs -o image-gen-lab/test-harness/ib-image-test-runner.exe
```
