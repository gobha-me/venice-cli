"""Offline multipart STT coverage against the loopback API."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tests._venice_fake_server import FakeVenice
from tests.test_fake_server import _NoProxyCase

MODEL = "openai/whisper-large-v3"
WAV = b"RIFF\x10\x00\x00\x00WAVEfmt fake audio"


class TestTranscribe(_NoProxyCase):
    def setUp(self):
        super().setUp()
        self.api = FakeVenice().start()
        self.addCleanup(self.api.stop)
        self.api.set_models("asr", [{"id": MODEL, "type": "asr"}])
        home = tempfile.TemporaryDirectory()
        self.addCleanup(home.cleanup)
        self.home = Path(home.name)
        self.audio = self.home / "upload.wav"
        self.audio.write_bytes(WAV)

    def run_cli(self, *args, audio=None):
        env = dict(os.environ, HOME=str(self.home), VENICE_API_KEY="test-fake-key",
                   VENICE_BASE_URL=self.api.base_url)
        return subprocess.run(
            [sys.executable, "-m", "venice", "transcribe", str(audio or self.audio),
             "--model", MODEL, "--yes", "--no-balance", *args],
            env=env, capture_output=True, text=True, timeout=20, check=False)

    def test_multipart_with_timestamps_and_language(self):
        result = self.run_cli("--timestamps", "--language", "en", "--json")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["timestamps"]["word"][0]["end"], 0.5)
        self.assertEqual(self.api.bodies("/audio/transcriptions"), [{
            "file": WAV, "model": MODEL, "language": "en",
            "timestamps": "true", "response_format": "json",
        }])
        self.assertEqual(self.api.paths, ["/models", "/audio/transcriptions"])
        self.assertEqual(self.api.requests[0]["query"], {"type": ["asr"]})

    def test_text_to_file(self):
        output = self.home / "transcript.txt"
        result = self.run_cli("--format", "text", "-o", str(output))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(output.read_text().strip(), "hello world")
        self.assertEqual(self.api.bodies("/audio/transcriptions")[0]["response_format"], "text")

    def test_invalid_upload_and_budget_gate_do_not_post(self):
        bad = self.home / "fake.wav"
        bad.write_text("not an audio file")
        result = self.run_cli(audio=bad)
        self.assertEqual(result.returncode, 2)
        self.assertIn("audio", result.stderr)
        self.assertEqual(self.api.paths, [])
        large = self.home / "large.wav"
        with large.open("wb") as handle:
            handle.write(WAV)
            handle.truncate(25 * 1024 * 1024 + 1)
        result = self.run_cli(audio=large)
        self.assertEqual(result.returncode, 2)
        self.assertIn("25 MiB", result.stderr)
        self.assertEqual(self.api.paths, [])
        for option in (("--max-spend", "100"), ("--dry-run",)):
            result = self.run_cli(*option)
            self.assertEqual(result.returncode, 1 if option[0] == "--max-spend" else 0)
            self.assertIn("unknown", result.stderr.lower())
            self.assertNotIn("/audio/transcriptions", self.api.paths)

    def test_configured_spend_cap_also_fails_closed(self):
        cfg = self.home / ".config" / "venice" / "config.json"
        cfg.parent.mkdir(parents=True)
        cfg.write_text(json.dumps({"defaults": {"max_spend": 100}}))
        result = self.run_cli()
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertNotIn("/audio/transcriptions", self.api.paths)

    def test_catalog_rejects_non_asr_model(self):
        self.api.set_models("asr", [{"id": "another", "type": "asr"}])
        result = self.run_cli()
        self.assertEqual(result.returncode, 6)
        self.assertNotIn("/audio/transcriptions", self.api.paths)

    def test_server_error_exit_codes(self):
        for status, code in ((400, 2), (413, 2), (415, 2), (429, 4)):
            with self.subTest(status=status):
                self.api.transcription_status = status
                result = self.run_cli()
                self.assertEqual(result.returncode, code, result.stderr)
                self.assertIn(str(status), result.stderr)
                self.assertEqual(result.stdout, "")


if __name__ == "__main__":
    unittest.main()
