"""End-to-end video flow with mocked HTTP. Drives the command handler with --yes.

Each generate sequence starts with the free /models?type=video catalog GET used
to resolve the default model (mirrors test_chat.py's catalog mock).
"""
import argparse
import base64
import contextlib
import http.client
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from venice import config
from tests.test_client import FakeResp

DEFAULT_MODEL = "seedance-2-0-text-to-video"
DEFAULT_CONSTRAINTS = {
    "durations": ["5s", "10s"],
    "resolutions": ["720p", "1080p"],
    "aspect_ratios": ["16:9", "9:16"],
}


def _catalog(*ids_with_default, constraints=None):
    """Build a /models?type=video response; first id carries the 'default' trait."""
    data = []
    for i, mid in enumerate(ids_with_default):
        traits = ["default"] if i == 0 else []
        data.append({
            "id": mid,
            "model_spec": {
                "traits": traits,
                "constraints": constraints or DEFAULT_CONSTRAINTS,
            },
        })
    return FakeResp(200, json.dumps({"data": data}).encode(), "application/json")


def _build_args(**overrides):
    base = dict(
        prompt="a koi pond at dawn",
        model=None,
        # #57 Class C1: None on the parser now; `_run_generate` resolves it.
        duration=None,
        resolution=None,
        aspect_ratio=None,
        negative_prompt=None,
        no_audio=False,
        # media inputs (#18)
        image=None,
        end_image=None,
        video=None,
        audio_input=None,
        reference_image=None,
        reference_video=None,
        reference_audio=None,
        scene_image=None,
        reference_video_duration=None,
        element=None,
        output=None,
        yes=True,
        background=False,
        dry_run=False,
        no_cleanup=False,
        max_spend=None,
        no_balance=True,
        poll_interval=0,
        max_wait=10,
        download_url=None,
        command="video",
    )
    base.update(overrides)
    return argparse.Namespace(**base)


class TestVideoFlow(unittest.TestCase):

    def setUp(self):
        # Hermetic: never read the developer's real ~/.config/venice/config.json.
        _cfg = mock.patch(
            "venice.userconfig.load_config",
            lambda *a, **k: {"version": 1, "mcpServers": {}, "defaults": {}},
        )
        _cfg.start()
        self.addCleanup(_cfg.stop)
        self.tmp = tempfile.TemporaryDirectory()
        self.cwd = os.getcwd()
        os.chdir(self.tmp.name)
        self.jobs_file = str(Path(self.tmp.name) / "video_jobs.json")
        _jobs = mock.patch.dict(
            os.environ, {config.ENV_VIDEO_JOBS_FILE: self.jobs_file}
        )
        _jobs.start()
        self.addCleanup(_jobs.stop)

    def tearDown(self):
        os.chdir(self.cwd)
        self.tmp.cleanup()

    def test_streaming_model_writes_mp4(self):
        from venice.commands import video

        responses = iter([
            _catalog(DEFAULT_MODEL),
            FakeResp(200, b'{"quote": 0.5}', "application/json"),
            FakeResp(
                200,
                b'{"model":"' + DEFAULT_MODEL.encode() + b'","queue_id":"vid12345678"}',
                "application/json",
            ),
            FakeResp(
                200,
                json.dumps({
                    "status": "PROCESSING",
                    "average_execution_time": 145000,
                    "execution_duration": 50000,
                }).encode(),
                "application/json",
            ),
            FakeResp(200, b"FAKEMP4BYTES", "video/mp4"),
            FakeResp(200, b'{"success": true}', "application/json"),
        ])

        with mock.patch.dict(os.environ, {"VENICE_API_KEY": "fake"}), \
             mock.patch("venice.client.urllib.request.urlopen", lambda *a, **kw: next(responses)), \
             mock.patch("venice.client.time.sleep"):
            rc = video._run_generate(_build_args())

        self.assertEqual(rc, 0)
        written = sorted(Path(".").glob("venice-video-*.mp4"))
        self.assertEqual(len(written), 1, f"expected 1 mp4, got {written}")
        self.assertEqual(written[0].read_bytes(), b"FAKEMP4BYTES")
        self.assertTrue(written[0].name.startswith("venice-video-vid12345"))

    def test_vps_model_fetches_download_url(self):
        from venice.commands import video

        url = "https://cdn.example.com/presigned?sig=abc"
        responses = iter([
            _catalog(DEFAULT_MODEL),
            FakeResp(200, b'{"quote": 0.5}', "application/json"),
            FakeResp(
                200,
                json.dumps({
                    "model": DEFAULT_MODEL,
                    "queue_id": "vpsjob123456",
                    "download_url": url,
                }).encode(),
                "application/json",
            ),
            FakeResp(
                200,
                json.dumps({
                    "status": "COMPLETED",
                    "average_execution_time": 145000,
                    "execution_duration": 144000,
                }).encode(),
                "application/json",
            ),
            FakeResp(200, b'{"success": true}', "application/json"),
        ])
        seen = []

        def fake_urlopen(req, timeout=None):
            seen.append(req.full_url)
            return next(responses)

        def fake_download(client, value, directory, **kwargs):
            seen.append(value)
            path = Path(directory) / ".download.tmp"
            path.write_bytes(b"PRESIGNEDMP4")
            return "video/mp4", path, len(b"PRESIGNEDMP4")

        with mock.patch.dict(os.environ, {"VENICE_API_KEY": "fake"}), \
             mock.patch("venice.client.urllib.request.urlopen", fake_urlopen), \
             mock.patch("venice.client.VeniceClient.download_url_to_temp", fake_download), \
             mock.patch("venice.client.time.sleep"):
            rc = video._run_generate(_build_args())

        self.assertEqual(rc, 0)
        written = sorted(Path(".").glob("venice-video-*.mp4"))
        self.assertEqual(len(written), 1, f"expected 1 mp4, got {written}")
        self.assertEqual(written[0].read_bytes(), b"PRESIGNEDMP4")
        # The queue-issued URL reaches only the guarded downloader seam.
        self.assertIn(url, seen)

    def test_presigned_status_download_preserves_recovery_on_short_body(self):
        from venice.commands import _video_jobs, video

        # Real HTTP response parser over a finite, offline byte stream. The
        # guarded opener is the transport boundary; the downloader and CLI
        # save/recovery path run unchanged.
        for length, success in ((16, False), (4, True), (None, True)):
            with self.subTest(length=length):
                queue_id = f"download-{length}"
                url = "https://cdn.example.test/video.mp4"
                _video_jobs.remember(queue_id, DEFAULT_MODEL, url)
                output = Path(f"{queue_id}.mp4")
                output.write_bytes(b"existing")
                header = (b"HTTP/1.1 200 OK\r\n"
                          b"Content-Type: video/mp4\r\n"
                          b"Connection: close\r\n")
                if length is not None:
                    header += f"Content-Length: {length}\r\n".encode()
                wire = header + b"\r\nDATA"

                class Socket:
                    def makefile(self, *args, **kwargs):
                        return io.BytesIO(wire)

                class Opener:
                    def open(self, req, timeout=None):
                        response = http.client.HTTPResponse(Socket())
                        response.begin()
                        return response

                api_paths = []

                def fake_urlopen(req, timeout=None):
                    if req.full_url.endswith("/video/retrieve"):
                        api_paths.append("retrieve")
                        return FakeResp(200, b'{"status":"COMPLETED"}')
                    if req.full_url.endswith("/video/complete"):
                        api_paths.append("complete")
                        return FakeResp(200, b'{"success":true}')
                    self.fail(f"unexpected API request: {req.full_url}")

                stderr = io.StringIO()
                with mock.patch.dict(os.environ, {"VENICE_API_KEY": "test-fake-key"}), \
                     mock.patch("venice.client.urllib.request.urlopen", fake_urlopen), \
                     mock.patch("venice.client._egress.build_https_opener", return_value=Opener()), \
                     contextlib.redirect_stderr(stderr):
                    rc = video._run_status(_build_args(
                        queue_id=queue_id, model=DEFAULT_MODEL, output=output))
                self.assertEqual(list(Path(".").glob(".venice-video-*.tmp")), [])
                if success:
                    self.assertEqual(rc, 0)
                    self.assertEqual(output.read_bytes(), b"DATA")
                    self.assertIsNone(_video_jobs.lookup(queue_id, DEFAULT_MODEL))
                    self.assertEqual(api_paths, ["retrieve", "complete"])
                else:
                    self.assertEqual(output.read_bytes(), b"existing")
                    self.assertEqual(_video_jobs.lookup(queue_id, DEFAULT_MODEL), url)
                    self.assertEqual(api_paths, ["retrieve"])
                    self.assertEqual(rc, 8)
                    self.assertIn("incomplete video download", stderr.getvalue())
                    self.assertIn(f"venice video-status {queue_id} --model {DEFAULT_MODEL}",
                                  stderr.getvalue())

    def test_dry_run_quotes_and_exits_zero(self):
        from venice.commands import video

        calls = []
        responses = iter([
            _catalog(DEFAULT_MODEL),
            FakeResp(200, b'{"quote": 0.5}', "application/json"),
        ])

        def fake_urlopen(req, timeout=None):
            calls.append(req.full_url)
            return next(responses)

        with mock.patch.dict(os.environ, {"VENICE_API_KEY": "fake"}), \
             mock.patch("venice.client.urllib.request.urlopen", fake_urlopen):
            rc = video._run_generate(_build_args(dry_run=True))

        self.assertEqual(rc, 0)
        self.assertEqual(len(calls), 2)
        self.assertTrue(calls[-1].endswith("/video/quote"))
        self.assertEqual(list(Path(".").glob("venice-video-*")), [])

    def test_background_prints_queue_id_to_stdout(self):
        from venice.commands import video

        responses = iter([
            _catalog(DEFAULT_MODEL),
            FakeResp(200, b'{"quote": 0.5}', "application/json"),
            FakeResp(
                200,
                b'{"model":"' + DEFAULT_MODEL.encode() + b'","queue_id":"BGVID99999"}',
                "application/json",
            ),
        ])

        with mock.patch.dict(os.environ, {"VENICE_API_KEY": "fake"}), \
             mock.patch("venice.client.urllib.request.urlopen", lambda *a, **kw: next(responses)), \
             mock.patch("sys.stdout") as out:
            rc = video._run_generate(_build_args(background=True))

        self.assertEqual(rc, 0)
        writes = "".join(c.args[0] for c in out.write.call_args_list)
        self.assertIn("BGVID99999", writes)

    def test_malformed_retrieve_keeps_queue_recovery_hint(self):
        from venice.commands import video

        responses = iter([
            _catalog(DEFAULT_MODEL),
            FakeResp(200, b'{"quote": 0.5}', "application/json"),
            FakeResp(
                200,
                b'{"queue_id":"vid12345678"}',
                "application/json",
            ),
            FakeResp(200, b"{broken", "application/json"),
        ])
        err = io.StringIO()
        with mock.patch.dict(os.environ, {"VENICE_API_KEY": "fake"}), \
             mock.patch(
                 "venice.client.urllib.request.urlopen",
                 lambda *a, **kw: next(responses),
             ), contextlib.redirect_stderr(err):
            rc = video._run_generate(_build_args())

        self.assertEqual(rc, 2)
        self.assertIn(
            f"venice video-status vid12345678 --model {DEFAULT_MODEL}",
            err.getvalue(),
        )
        self.assertNotIn("Traceback", err.getvalue())

    def test_background_vps_url_is_stored_but_never_printed(self):
        from venice.commands import _video_jobs, video

        url = "https://cdn.example/video?signature=transcript-secret"
        responses = iter([
            _catalog(DEFAULT_MODEL),
            FakeResp(200, b'{"quote": 0.5}', "application/json"),
            FakeResp(200, json.dumps({
                "queue_id": "BGVPS12345", "download_url": url,
            }).encode(), "application/json"),
        ])
        stdout = io.StringIO()
        stderr = io.StringIO()
        with mock.patch.dict(os.environ, {"VENICE_API_KEY": "fake"}), \
             mock.patch("venice.client.urllib.request.urlopen", lambda *a, **kw: next(responses)), \
             mock.patch("sys.stdout", stdout), mock.patch("sys.stderr", stderr):
            rc = video._run_generate(_build_args(background=True))

        self.assertEqual(rc, 0)
        self.assertIn("BGVPS12345", stdout.getvalue())
        self.assertNotIn(url, stdout.getvalue() + stderr.getvalue())
        self.assertNotIn("transcript-secret", stdout.getvalue() + stderr.getvalue())
        self.assertEqual(_video_jobs.lookup("BGVPS12345", DEFAULT_MODEL), url)

    def test_unknown_model_returns_exit_6(self):
        from venice.commands import video

        responses = iter([_catalog(DEFAULT_MODEL)])

        with mock.patch.dict(os.environ, {"VENICE_API_KEY": "fake"}), \
             mock.patch("venice.client.urllib.request.urlopen", lambda *a, **kw: next(responses)):
            rc = video._run_generate(_build_args(model="no-such-model"))

        self.assertEqual(rc, 6)
        self.assertEqual(list(Path(".").glob("venice-video-*")), [])

    def test_current_catalog_values_reach_matching_quote_and_queue_bodies(self):
        from venice.commands import video

        constraints = {
            "durations": ["1s", "17s", "auto"],
            "resolutions": ["2K", "768P"],
            "aspect_ratios": ["adaptive", "9:21"],
        }
        seen = {}

        def fake_urlopen(req, timeout=None):
            if "type=video" in req.full_url:
                return _catalog(DEFAULT_MODEL, constraints=constraints)
            if req.full_url.endswith("/video/quote"):
                seen["quote"] = json.loads(req.data.decode())
                return FakeResp(200, b'{"quote": 0.5}', "application/json")
            if req.full_url.endswith("/video/queue"):
                seen["queue"] = json.loads(req.data.decode())
                return FakeResp(200, b'{"queue_id":"newvalues123"}', "application/json")
            raise AssertionError(f"unexpected call: {req.full_url}")

        with mock.patch.dict(os.environ, {"VENICE_API_KEY": "fake"}), \
             mock.patch("venice.client.urllib.request.urlopen", fake_urlopen), \
             mock.patch("sys.stdout"):
            rc = video._run_generate(_build_args(
                duration="17s", resolution="2K", aspect_ratio="adaptive",
                background=True,
            ))

        self.assertEqual(rc, 0)
        for field in ("duration", "resolution", "aspect_ratio"):
            self.assertEqual(seen["quote"][field], seen["queue"][field])

    def test_model_specific_rejection_stops_before_quote(self):
        from venice.commands import video

        calls = []

        def fake_urlopen(req, timeout=None):
            calls.append(req.full_url)
            return _catalog(DEFAULT_MODEL)

        err = io.StringIO()
        with mock.patch.dict(os.environ, {"VENICE_API_KEY": "fake"}), \
             mock.patch("venice.client.urllib.request.urlopen", fake_urlopen), \
             contextlib.redirect_stderr(err):
            rc = video._run_generate(_build_args(duration="17s"))

        self.assertEqual(rc, 2)
        self.assertEqual(len(calls), 1)
        self.assertIn("duration '17s' is not supported", err.getvalue())
        self.assertIn("5s, 10s", err.getvalue())

    def test_validator_uses_selected_model_and_accepts_current_values(self):
        from venice.commands import video

        first = {
            "durations": ["1s", "17s", "auto"],
            "resolutions": ["2K", "768P"],
            "aspect_ratios": ["adaptive", "9:21"],
        }
        second = {
            "durations": ["5s"],
            "resolutions": ["720p"],
            "aspect_ratios": ["16:9"],
        }
        models = [
            {"id": "current", "model_spec": {"constraints": first}},
            {"id": "other", "model_spec": {"constraints": second}},
        ]
        requests = (
            {"duration": "1s", "resolution": "2K", "aspect_ratio": "adaptive"},
            {"duration": "17s", "resolution": "768P", "aspect_ratio": "9:21"},
            {"duration": "auto"},
        )
        for request in requests:
            with self.subTest(request=request):
                video.validate_model_options(models, "current", **request)
        with self.assertRaisesRegex(ValueError, "not supported"):
            video.validate_model_options(models, "other", **requests[0])

    def test_catalog_outage_stops_before_quote_with_or_without_explicit_model(self):
        from venice.commands import video

        for model in (None, DEFAULT_MODEL):
            with self.subTest(model=model):
                err = io.StringIO()
                with mock.patch.dict(os.environ, {"VENICE_API_KEY": "fake"}), \
                     mock.patch.object(video._models, "catalog", return_value=None), \
                     contextlib.redirect_stderr(err):
                    rc = video._run_generate(_build_args(model=model))

                self.assertEqual(rc, 2)
                self.assertIn("could not fetch the live video catalog", err.getvalue())
                self.assertNotIn("pass --model", err.getvalue())

    def test_missing_constraints_and_unsupported_default_fail_loud(self):
        from venice.commands import video

        cases = [
            ({"data": [{"id": DEFAULT_MODEL, "model_spec": {"traits": ["default"]}}]},
             "has no constraints object"),
            ({"data": [{
                "id": DEFAULT_MODEL,
                "model_spec": {
                    "traits": ["default"],
                    "constraints": {
                        "durations": "5s",
                        "resolutions": [],
                        "aspect_ratios": [],
                    },
                },
            }]}, "invalid constraints.durations"),
            ({"data": [{
                "id": DEFAULT_MODEL,
                "model_spec": {
                    "traits": ["default"],
                    "constraints": {
                        "durations": ["10s"],
                        "resolutions": [],
                        "aspect_ratios": [],
                    },
                },
            }]}, "duration '5s' is not supported"),
        ]
        for doc, message in cases:
            with self.subTest(message=message):
                calls = []

                def fake_urlopen(req, timeout=None):
                    calls.append(req.full_url)
                    return FakeResp(200, json.dumps(doc).encode(), "application/json")

                err = io.StringIO()
                with mock.patch.dict(os.environ, {"VENICE_API_KEY": "fake"}), \
                     mock.patch("venice.client.urllib.request.urlopen", fake_urlopen), \
                     contextlib.redirect_stderr(err):
                    rc = video._run_generate(_build_args())
                self.assertEqual(rc, 2)
                self.assertEqual(len(calls), 1)
                self.assertIn(message, err.getvalue())

    def test_parser_accepts_catalog_driven_values(self):
        from venice.commands import video

        parser = argparse.ArgumentParser()
        subparsers = parser.add_subparsers(dest="command")
        video.register(subparsers)
        args = parser.parse_args([
            "video", "p", "--duration", "1s", "--resolution", "768P",
            "--aspect-ratio", "9:21",
        ])
        self.assertEqual((args.duration, args.resolution, args.aspect_ratio),
                         ("1s", "768P", "9:21"))

    def test_config_value_is_validated_against_selected_model(self):
        from venice.commands import video

        doc = {"version": 1, "mcpServers": {},
               "defaults": {"video": {"duration": "99s"}}}
        calls = []

        def fake_urlopen(req, timeout=None):
            calls.append(req.full_url)
            return _catalog(DEFAULT_MODEL)

        with mock.patch("venice.userconfig.load_config", lambda *a, **k: doc), \
             mock.patch.dict(os.environ, {"VENICE_API_KEY": "fake"}), \
             mock.patch("venice.client.urllib.request.urlopen", fake_urlopen), \
             contextlib.redirect_stderr(io.StringIO()):
            rc = video._run_generate(_build_args(duration=None))
        self.assertEqual(rc, 2)
        self.assertEqual(len(calls), 1)

    def test_missing_api_key_returns_exit_2(self):
        from venice.commands import video

        with mock.patch.dict(os.environ, {}, clear=True):
            empty = tempfile.TemporaryDirectory()
            os.environ["HOME"] = empty.name
            try:
                import importlib
                import venice.auth as _auth
                import venice.config as _cfg
                importlib.reload(_cfg)
                importlib.reload(_auth)
                rc = video._run_generate(_build_args())
            finally:
                empty.cleanup()
        self.assertEqual(rc, 2)


class TestVideoMediaInputs(unittest.TestCase):
    """Issue #18: image-to-video, reference inputs, and @Element JSON."""

    def setUp(self):
        _cfg = mock.patch(
            "venice.userconfig.load_config",
            lambda *a, **k: {"version": 1, "mcpServers": {}, "defaults": {}},
        )
        _cfg.start()
        self.addCleanup(_cfg.stop)
        self.tmp = tempfile.TemporaryDirectory()
        self.cwd = os.getcwd()
        os.chdir(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)
        self.addCleanup(lambda: os.chdir(self.cwd))

    def _run_full(self, args):
        """Drive the whole quote->queue->retrieve->save flow, capturing the JSON
        bodies POSTed to /video/quote and /video/queue."""
        from venice.commands import video

        responses = iter([
            _catalog(DEFAULT_MODEL),
            FakeResp(200, b'{"quote": 0.5}', "application/json"),
            FakeResp(
                200,
                b'{"model":"' + DEFAULT_MODEL.encode() + b'","queue_id":"vid12345678"}',
                "application/json",
            ),
            FakeResp(
                200,
                json.dumps({"status": "PROCESSING", "average_execution_time": 1000,
                            "execution_duration": 500}).encode(),
                "application/json",
            ),
            FakeResp(200, b"FAKEMP4BYTES", "video/mp4"),
            FakeResp(200, b'{"success": true}', "application/json"),
        ])
        captured = {}

        def fake_urlopen(req, timeout=None):
            if req.full_url.endswith("/video/quote"):
                captured["quote"] = json.loads(req.data.decode("utf-8"))
            elif req.full_url.endswith("/video/queue"):
                captured["queue"] = json.loads(req.data.decode("utf-8"))
            return next(responses)

        with mock.patch.dict(os.environ, {"VENICE_API_KEY": "fake"}), \
             mock.patch("venice.client.urllib.request.urlopen", fake_urlopen), \
             mock.patch("venice.client.time.sleep"):
            rc = video._run_generate(args)
        return rc, captured

    def _run_prevalidation(self, args):
        """Run with only the catalog GET stubbed; used for inputs expected to
        fail in _collect_media, before any quote POST. Returns (rc, urls_hit)."""
        from venice.commands import video

        calls = []

        def fake_urlopen(req, timeout=None):
            calls.append(req.full_url)
            return _catalog(DEFAULT_MODEL)

        with mock.patch.dict(os.environ, {"VENICE_API_KEY": "fake"}), \
             mock.patch("venice.client.urllib.request.urlopen", fake_urlopen):
            rc = video._run_generate(args)
        return rc, calls

    def test_image_file_encoded_as_data_url(self):
        Path("frame.png").write_bytes(b"PNGDATA")
        rc, cap = self._run_full(_build_args(image="frame.png"))
        self.assertEqual(rc, 0)
        iu = cap["queue"]["image_url"]
        self.assertTrue(iu.startswith("data:image/png;base64,"))
        self.assertEqual(base64.b64decode(iu.split(",", 1)[1]), b"PNGDATA")
        # image conditioning is queue-only (QuoteVideoRequest rejects it)
        self.assertNotIn("image_url", cap["quote"])

    def test_status_config_fills_no_cleanup_but_never_the_model(self):
        """#57 Class B: the status handler shares the `video` section, but on a
        status call `--model` is job IDENTITY (it goes in the /video/retrieve
        body), not a preference -- config must not retarget a queued job."""
        from venice.commands import video

        doc = {"version": 1, "mcpServers": {},
               "defaults": {"video": {"model": "cfg-model", "no_cleanup": True}}}
        args = argparse.Namespace(
            queue_id="vid12345678", model="queued-with-this", output=None,
            poll_interval=0.0, max_wait=1.0, no_cleanup=None, download_url=None,
            command="video-status",
        )
        seen = {}

        # (client, model, queue_id, download_url, output, poll, max_wait, no_cleanup)
        def fake_retrieve(client, model, *a, **kw):
            seen["model"] = model
            seen["no_cleanup"] = a[5]
            return 0

        with mock.patch("venice.userconfig.load_config", lambda *a, **k: doc), \
             mock.patch.dict(os.environ, {"VENICE_API_KEY": "fake"}), \
             mock.patch.object(video, "_retrieve_and_save", fake_retrieve):
            rc = video._run_status(args)

        self.assertEqual(rc, 0)
        self.assertIs(seen["no_cleanup"], True)          # the key we wanted
        self.assertEqual(seen["model"], "queued-with-this")  # NOT "cfg-model"

    def test_config_no_audio_reaches_quote_and_queue(self):
        """#57 Class B: _shared_params feeds BOTH bodies, so defaults.video.no_audio
        must show up in each; --with-audio clears it."""
        doc = {"version": 1, "mcpServers": {},
               "defaults": {"video": {"no_audio": True}}}
        with mock.patch("venice.userconfig.load_config", lambda *a, **k: doc):
            rc, cap = self._run_full(_build_args(no_audio=None))
        self.assertEqual(rc, 0)
        self.assertIs(cap["quote"]["audio"], False)
        self.assertIs(cap["queue"]["audio"], False)

    def test_explicit_with_audio_beats_config(self):
        doc = {"version": 1, "mcpServers": {},
               "defaults": {"video": {"no_audio": True}}}
        with mock.patch("venice.userconfig.load_config", lambda *a, **k: doc):
            rc, cap = self._run_full(_build_args(no_audio=False))
        self.assertEqual(rc, 0)
        self.assertNotIn("audio", cap["queue"])  # key omitted, server default applies

    def test_image_url_passthrough(self):
        rc, cap = self._run_full(_build_args(image="https://x.test/a.png"))
        self.assertEqual(rc, 0)
        self.assertEqual(cap["queue"]["image_url"], "https://x.test/a.png")

    def test_reference_images_array_mixed_file_and_url(self):
        Path("a.png").write_bytes(b"AAA")
        rc, cap = self._run_full(
            _build_args(reference_image=["a.png", "https://x.test/b.png"])
        )
        self.assertEqual(rc, 0)
        refs = cap["queue"]["reference_image_urls"]
        self.assertEqual(len(refs), 2)
        self.assertTrue(refs[0].startswith("data:image/png;base64,"))
        self.assertEqual(base64.b64decode(refs[0].split(",", 1)[1]), b"AAA")
        self.assertEqual(refs[1], "https://x.test/b.png")

    def test_reference_arrays_accept_schema_maxima_and_reject_one_more(self):
        from venice.commands import video

        cases = (
            ("reference_image", video.REF_IMAGE_MAX),
            ("reference_video", video.REF_VIDEO_MAX),
            ("reference_audio", video.REF_AUDIO_MAX),
        )
        for attr, cap in cases:
            with self.subTest(attr=attr, count=cap):
                args = _build_args(**{
                    attr: [f"https://x.test/{i}" for i in range(cap)]
                })
                _quote, queue, rc = video._collect_media(args)
                self.assertIsNone(rc)
                self.assertEqual(len(queue[f"{attr}_urls"]), cap)
            with self.subTest(attr=attr, count=cap + 1):
                args = _build_args(**{
                    attr: [f"https://x.test/{i}" for i in range(cap + 1)]
                })
                with contextlib.redirect_stderr(io.StringIO()):
                    _quote, _queue_body, rc = video._collect_media(args)
                self.assertEqual(rc, 2)

    def test_reference_video_duration_is_quote_only(self):
        rc, cap = self._run_full(_build_args(
            video="https://x.test/in.mp4",
            reference_video=["https://x.test/ref.mp4"],
            reference_video_duration=7.0,
        ))
        self.assertEqual(rc, 0)
        # duration prices the R2V tier -> quote only, never on the queue body
        self.assertEqual(cap["quote"]["reference_video_total_duration"], 7.0)
        self.assertNotIn("reference_video_total_duration", cap["queue"])
        # video_url is valid on both endpoints
        self.assertEqual(cap["quote"]["video_url"], "https://x.test/in.mp4")
        self.assertEqual(cap["queue"]["video_url"], "https://x.test/in.mp4")
        self.assertEqual(cap["queue"]["reference_video_urls"], ["https://x.test/ref.mp4"])

    def test_element_json_encodes_nested_path(self):
        Path("hero.png").write_bytes(b"HERO")
        el = json.dumps({
            "frontal_image_url": "hero.png",
            "reference_image_urls": ["https://x.test/r.png"],
        })
        rc, cap = self._run_full(_build_args(element=[el]))
        self.assertEqual(rc, 0)
        elements = cap["queue"]["elements"]
        self.assertEqual(len(elements), 1)
        front = elements[0]["frontal_image_url"]
        self.assertTrue(front.startswith("data:image/png;base64,"))
        self.assertEqual(base64.b64decode(front.split(",", 1)[1]), b"HERO")
        self.assertEqual(elements[0]["reference_image_urls"], ["https://x.test/r.png"])

    def test_scene_image_over_cap_exits_2_before_quote(self):
        rc, calls = self._run_prevalidation(
            _build_args(scene_image=[f"https://x.test/{i}.png" for i in range(5)])
        )
        self.assertEqual(rc, 2)
        self.assertTrue(all(not c.endswith("/video/quote") for c in calls))

    def test_missing_image_file_exits_2_before_quote(self):
        rc, calls = self._run_prevalidation(_build_args(image="does-not-exist.png"))
        self.assertEqual(rc, 2)
        self.assertTrue(all(not c.endswith("/video/quote") for c in calls))

    def test_bad_element_json_exits_2_before_quote(self):
        rc, calls = self._run_prevalidation(_build_args(element=["{not valid json"]))
        self.assertEqual(rc, 2)
        self.assertTrue(all(not c.endswith("/video/quote") for c in calls))


class TestPollCadenceReachesRetrieve(unittest.TestCase):
    """#57 Class C2: the poll literals live in `_shared.resolve_poll`,
    called by the handler, not on the parser.

    `_build_args` and every hand-built status Namespace in this file set
    poll_interval/max_wait themselves, so they all keep passing if a handler
    drops that call. Only parsing the REAL parser exposes it -- and a leftover
    None is a TypeError inside the poll loop that a fast job never reaches.
    """

    def setUp(self):
        _cfg = mock.patch(
            "venice.userconfig.load_config",
            lambda *a, **k: {"version": 1, "mcpServers": {}, "defaults": {}},
        )
        _cfg.start()
        self.addCleanup(_cfg.stop)
        # These drive the real handler, which SAVES the downloaded media into the
        # cwd. Without the chdir they drop artifacts in the repo root -- one got
        # committed before this was caught. Every other file-writing class in
        # this suite does the same.
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        cwd = os.getcwd()
        os.chdir(self.tmp.name)
        self.addCleanup(lambda: os.chdir(cwd))

    @staticmethod
    def _parse(*argv):
        from venice import cli
        return cli.build_parser().parse_args(list(argv))

    def _spy(self):
        seen = {}

        # (client, model, queue_id, download_url, output, poll, max_wait, cleanup)
        def fake(client, model, queue_id, download_url, output,
                 poll_interval, max_wait, *a, **kw):
            seen.update(poll_interval=poll_interval, max_wait=max_wait)
            return 0

        return seen, fake

    def test_generate_uses_the_builtin_cadence(self):
        """The generate half. Without this, reverting `_run_generate`'s
        `resolve_poll` call left the WHOLE of test_video green."""
        from venice.commands import video

        responses = iter([
            _catalog(DEFAULT_MODEL),
            FakeResp(200, b'{"quote": 0.5}', "application/json"),
            FakeResp(
                200,
                b'{"model":"' + DEFAULT_MODEL.encode() + b'","queue_id":"vid12345678"}',
                "application/json",
            ),
        ])
        seen, fake = self._spy()
        with mock.patch.dict(os.environ, {"VENICE_API_KEY": "fake"}), \
             mock.patch("venice.client.urllib.request.urlopen",
                        lambda *a, **kw: next(responses)), \
             mock.patch.object(video, "_retrieve_and_save", fake):
            rc = video._run_generate(
                self._parse("video", "a prompt", "--yes", "--no-balance"))
        self.assertEqual(rc, 0)
        self.assertEqual(seen["poll_interval"], config.VIDEO_POLL_INTERVAL_SEC)
        self.assertEqual(seen["max_wait"], config.VIDEO_POLL_MAX_WAIT_SEC)

    def test_status_uses_the_builtin_cadence(self):
        from venice.commands import video

        seen, fake = self._spy()
        with mock.patch.dict(os.environ, {"VENICE_API_KEY": "fake"}), \
             mock.patch.object(video, "_retrieve_and_save", fake):
            rc = video._run_status(
                self._parse("video-status", "vid12345678", "--model", "m"))
        self.assertEqual(rc, 0)
        self.assertEqual(seen["poll_interval"], config.VIDEO_POLL_INTERVAL_SEC)
        self.assertEqual(seen["max_wait"], config.VIDEO_POLL_MAX_WAIT_SEC)

    def test_config_cadence_reaches_status(self):
        from venice.commands import video

        doc = {"version": 1, "mcpServers": {},
               "defaults": {"video": {"poll_interval": 1.5, "max_wait": 45}}}
        seen, fake = self._spy()
        with mock.patch("venice.userconfig.load_config", lambda *a, **k: doc), \
             mock.patch.dict(os.environ, {"VENICE_API_KEY": "fake"}), \
             mock.patch.object(video, "_retrieve_and_save", fake):
            rc = video._run_status(
                self._parse("video-status", "vid12345678", "--model", "m"))
        self.assertEqual(rc, 0)
        self.assertEqual(seen["poll_interval"], 1.5)
        self.assertEqual(seen["max_wait"], 45.0)

    def test_explicit_flag_beats_config_cadence(self):
        from venice.commands import video

        doc = {"version": 1, "mcpServers": {},
               "defaults": {"video": {"poll_interval": 1.5, "max_wait": 45}}}
        seen, fake = self._spy()
        with mock.patch("venice.userconfig.load_config", lambda *a, **k: doc), \
             mock.patch.dict(os.environ, {"VENICE_API_KEY": "fake"}), \
             mock.patch.object(video, "_retrieve_and_save", fake):
            rc = video._run_status(self._parse(
                "video-status", "vid12345678", "--model", "m", "--max-wait", "7"))
        self.assertEqual(rc, 0)
        self.assertEqual(seen["max_wait"], 7.0)
        self.assertEqual(seen["poll_interval"], 1.5)  # config still fills the other


if __name__ == "__main__":
    unittest.main()
