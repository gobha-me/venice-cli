"""Pin the CLI cleanup request after a video has been saved successfully."""

import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock
from urllib.parse import urlsplit

from tests.test_client import FakeResp
from venice import config
from venice.client import VeniceClient
from venice.commands import video


class TestVideoCliCleanup(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.output = self.directory / "saved.mp4"
        self.queue_id = "cleanup-job-123"
        self.model = "cleanup-model"
        self.media = b"video bytes for cleanup regression"
        self.requests = []
        self.client = VeniceClient("test-fake-key", base_url="https://api.example.test")
        # Keep the real metadata cleanup inside this test's temporary directory.
        environment = mock.patch.dict(
            os.environ,
            {config.ENV_VIDEO_JOBS_FILE: str(self.directory / "jobs.json")},
        )
        environment.start()
        self.addCleanup(environment.stop)

    def urlopen(self, request, timeout=None):
        path = urlsplit(request.full_url).path
        self.requests.append((request.get_method(), path, json.loads(request.data)))
        if path == "/video/retrieve":
            return FakeResp(200, self.media, "video/mp4")
        if path == "/video/complete":
            # Never release the remote job before its bytes are safely saved.
            self.assertEqual(self.output.read_bytes(), self.media)
            return FakeResp(200, b'{"success": true}')
        self.fail(f"unexpected HTTP request: {path}")

    def retrieve(self, *, no_cleanup, output=None):
        stdout = io.StringIO()
        stderr = io.StringIO()
        with (
            mock.patch("venice.client.urllib.request.urlopen", self.urlopen),
            contextlib.redirect_stdout(stdout),
            contextlib.redirect_stderr(stderr),
        ):
            result = video._retrieve_and_save(
                self.client, self.model, self.queue_id, None,
                self.output if output is None else output,
                0.0, 1.0, no_cleanup=no_cleanup,
            )
        return result, stdout.getvalue(), stderr.getvalue()

    def test_saved_video_cleanup_posts_only_the_queue_id(self):
        result, stdout, _stderr = self.retrieve(no_cleanup=False)

        self.assertEqual(result, 0)
        self.assertEqual(self.output.read_bytes(), self.media)
        self.assertEqual(stdout, str(self.output.resolve()) + "\n")
        self.assertEqual(self.requests, [
            ("POST", "/video/retrieve", {
                "model": self.model, "queue_id": self.queue_id,
            }),
            ("POST", "/video/complete", {"queue_id": self.queue_id}),
        ])

    def test_no_cleanup_saves_video_without_completing_the_job(self):
        result, _stdout, _stderr = self.retrieve(no_cleanup=True)

        self.assertEqual(result, 0)
        self.assertEqual(self.output.read_bytes(), self.media)
        self.assertEqual(self.requests, [
            ("POST", "/video/retrieve", {
                "model": self.model, "queue_id": self.queue_id,
            }),
        ])

    def test_failed_save_does_not_complete_the_job(self):
        output = self.directory / "missing-directory" / "video.mp4"
        result, stdout, stderr = self.retrieve(no_cleanup=False, output=output)

        self.assertEqual(result, 9)
        self.assertEqual(stdout, "")
        self.assertIn("could not write", stderr)
        self.assertFalse(output.exists())
        self.assertEqual(self.requests, [
            ("POST", "/video/retrieve", {
                "model": self.model, "queue_id": self.queue_id,
            }),
        ])
