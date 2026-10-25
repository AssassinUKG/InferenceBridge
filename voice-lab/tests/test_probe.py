import hashlib
import importlib.util
import tempfile
import unittest
from pathlib import Path


PROBE_PATH = Path(__file__).resolve().parents[1] / "probe.py"
SPEC = importlib.util.spec_from_file_location("voice_probe", PROBE_PATH)
assert SPEC and SPEC.loader
probe = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(probe)


class VoiceProbeTests(unittest.TestCase):
    def test_pinned_manifest_is_valid(self):
        manifest = probe.load_manifest()
        self.assertEqual("ggml-org/Qwen3-ASR-1.7B-GGUF", manifest["asr"]["repo"])

    def test_rejects_unsafe_asset_name(self):
        original = probe.MANIFEST
        with tempfile.TemporaryDirectory() as temporary:
            probe.MANIFEST = Path(temporary) / "manifest.json"
            manifest = original.read_text(encoding="utf-8").replace(
                '"Qwen3-ASR-1.7B-Q8_0.gguf"', '"../unsafe.gguf"'
            )
            probe.MANIFEST.write_text(manifest, encoding="utf-8")
            try:
                with self.assertRaises(probe.ProbeError):
                    probe.load_manifest()
            finally:
                probe.MANIFEST = original

    def test_verifier_checks_size_and_sha256(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "tiny.gguf"
            path.write_bytes(b"verified")
            item = {
                "size": 8,
                "sha256": hashlib.sha256(b"verified").hexdigest(),
            }
            self.assertTrue(probe.verify(path, item))
            self.assertFalse(probe.verify(path, {**item, "size": 9}))
            self.assertFalse(probe.verify(path, {**item, "sha256": "0" * 64}))

    def test_asr_text_extraction_requires_marker_and_words(self):
        self.assertEqual(
            "Hello from Inference Bridge.",
            probe.extract_asr_text("language English<asr_text>Hello from Inference Bridge.\n"),
        )
        self.assertEqual("", probe.extract_asr_text("model loaded successfully"))
        self.assertEqual("", probe.extract_asr_text("<asr_text>\n"))


if __name__ == "__main__":
    unittest.main()
