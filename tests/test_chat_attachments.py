"""Explicit chat images: real local files and loopback SDK requests."""
import base64
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tests._venice_fake_server import FakeVenice, PNG_BYTES
from tests.test_fake_server import _HAS_OPENAI, _NoProxyCase

VISION = "fixture-vision"
TEXT = "fixture-text"
DATA_URL = "data:image/png;base64," + base64.b64encode(PNG_BYTES).decode()


@unittest.skipUnless(_HAS_OPENAI, "SDK not installed")
class TestChatAttachments(_NoProxyCase):
    def setUp(self):
        super().setUp()
        self.api = FakeVenice().start()
        self.addCleanup(self.api.stop)
        self.api.set_models("text", [
            {"id": VISION, "type": "text", "model_spec": {"traits": ["default"],
                "capabilities": {"supportsVision": True}}},
            {"id": TEXT, "type": "text", "model_spec": {"capabilities": {"supportsVision": False}}},
        ])
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        self.image = self.home / "screenshot.png"
        self.image.write_bytes(PNG_BYTES)
        self.sessions = self.home / "sessions"

    def run_cli(self, *args, stdin=""):
        env = dict(os.environ, HOME=str(self.home), VENICE_API_KEY="test-fake-key",
                   VENICE_BASE_URL=self.api.base_url, VENICE_SESSIONS_DIR=str(self.sessions),
                   VENICE_TRACE_API="")
        return subprocess.run([sys.executable, "-m", "venice", "chat", *args],
                              input=stdin, env=env, capture_output=True, text=True,
                              timeout=25, check=False)

    def test_one_shot_repeated_images_are_native_user_parts(self):
        self.api.reply("answer")
        result = self.run_cli("look", "--image", str(self.image), "--image", str(self.image),
                              "--model", VISION, "--json")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.api.bodies("/chat/completions")[0]["messages"], [{
            "role": "user", "content": [{"type": "text", "text": "look"},
                *({"type": "image_url", "image_url": {"url": DATA_URL}} for _ in range(2))],
        }])
        self.assertNotIn(DATA_URL, result.stdout + result.stderr)
        self.assertEqual(self.api.paths, ["/models", "/chat/completions"])

    def test_nonvision_and_invalid_file_do_not_send_paid_request(self):
        result = self.run_cli("look", "--image", str(self.image), "--model", TEXT)
        self.assertEqual(result.returncode, 2)
        self.assertIn("vision", result.stderr.lower())
        self.assertNotIn("/chat/completions", self.api.paths)
        invalid = self.home / "invalid.png"
        invalid.write_text("not image")
        huge = self.home / "huge.png"
        with huge.open("wb") as handle:
            handle.write(PNG_BYTES)
            handle.truncate(25 * 1024 * 1024 + 1)
        hidden = self.home / ".venice" / "hidden.png"
        hidden.parent.mkdir()
        hidden.write_bytes(PNG_BYTES)
        link = self.home / "link.png"
        link.symlink_to(hidden)
        for path in (invalid, huge, link):
            with self.subTest(path=path.name):
                self.api.reset()
                result = self.run_cli("look", "--image", str(path), "--model", VISION)
                self.assertEqual(result.returncode, 2)
                self.assertIn("image", result.stderr.lower())
                self.assertNotIn(DATA_URL, result.stderr)
                self.assertNotIn("/chat/completions", self.api.paths)

    def test_repl_history_and_resume_retain_image_without_duplicate_upload(self):
        self.api.reply("first")
        self.api.reply("second")
        result = self.run_cli("-i", "look", "--image", str(self.image), "--model", VISION,
                              stdin="next\n/exit\n")
        self.assertEqual(result.returncode, 0, result.stderr)
        first, second = self.api.bodies("/chat/completions")
        image_message = first["messages"][-1]
        self.assertEqual(image_message["content"][1]["image_url"]["url"], DATA_URL)
        self.assertEqual(second["messages"][0], image_message)
        self.assertEqual(second["messages"][-1], {"role": "user", "content": "next"})
        saved = list(self.sessions.glob("*.json"))
        self.assertEqual(len(saved), 1)
        self.assertIn(image_message, json.loads(saved[0].read_text())["messages"])
        self.image.unlink()  # resume uses persisted native content, not the original file
        self.api.reply("resumed")
        result = self.run_cli("--resume", saved[0].stem, "again", stdin="/exit\n")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(image_message, self.api.bodies("/chat/completions")[-1]["messages"])

    def test_ephemeral_does_not_persist_image_or_trace(self):
        self.api.reply("answer")
        trace = self.home / "trace.jsonl"
        result = self.run_cli("-i", "look", "--image", str(self.image), "--model", VISION,
                              "--ephemeral", "--trace-api", str(trace), stdin="/exit\n")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(list(self.sessions.glob("*.json")))
        self.assertFalse(trace.exists())

    def test_manual_compaction_preserves_earlier_native_attachment(self):
        self.api.reply("first")
        self.api.reply("second")
        self.api.reply("compact summary")
        self.api.reply("after")
        result = self.run_cli("-i", "look", "--image", str(self.image), "--model", VISION,
                              stdin="next\n/compact 1\nafter\n/exit\n")
        self.assertEqual(result.returncode, 0, result.stderr)
        first, second, summary, final = self.api.bodies("/chat/completions")
        image_message = first["messages"][-1]
        self.assertIn(image_message, second["messages"])
        self.assertNotIn(DATA_URL, json.dumps(summary))
        self.assertIn("look", summary["messages"][-1]["content"])
        self.assertEqual(final["messages"].count(image_message), 1)
        saved = list(self.sessions.glob("*.json"))[0]
        self.assertIn(image_message, json.loads(saved.read_text())["messages"])
        self.assertNotIn(DATA_URL, result.stderr + result.stdout)

    def test_auto_compaction_keeps_attachments(self):
        self.api.reply_usage({}, prompt_tokens=1000)
        self.api.reply_usage({}, prompt_tokens=1000)
        self.api.reply("summary")
        self.api.reply("third")
        result = self.run_cli("-i", "look", "--image", str(self.image), "--model", VISION,
                              "--auto-compact", "--compact-threshold", "10",
                              "--compact-keep-turns", "1", stdin="next\nthird\n/exit\n")
        self.assertEqual(result.returncode, 0, result.stderr)
        calls = self.api.bodies("/chat/completions")
        self.assertGreaterEqual(len(calls), 4)
        first = calls[0]["messages"][-1]
        self.assertEqual(calls[-1]["messages"].count(first), 1)
