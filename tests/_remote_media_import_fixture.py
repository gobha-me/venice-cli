"""Isolated loopback fixtures for testing remote media import integrity."""
import asyncio
import contextlib
import json
import sqlite3
import tempfile
import threading
import urllib.request
from pathlib import Path
from unittest import mock

from tests import _venice_fake_server as fake
from tests import test_mcp_http as http_fixture
from venice import _egress
from venice.client import VeniceClient

PNG = b"\x89PNG\r\n\x1a\n" + b"fixture" * 8
_FIXTURE_URL = "https://fixture.invalid/media.png"
_ERROR = {"status": "error", "message": "media import failed validation or download policy"}


class RemoteMediaImportFixture:
    def import_case(self, *, body=PNG, length=None, mime="image/png", redirect=None,
                    pause=False, omit_length=False, expected_ok=False):
        from venice.mcp_server import build_http_server

        release = threading.Event()
        make_handler = fake._make_handler

        def media_handler(api):
            base = make_handler(api)

            class Handler(base):
                def do_GET(self):
                    self._dispatch("GET")
                    self.send_response(302 if redirect else 200)
                    self.send_header("Content-Type", mime)
                    if not omit_length:
                        self.send_header("Content-Length", str(len(body) if length is None else length))
                    self.send_header("Connection", "close")
                    if redirect:
                        self.send_header("Location", redirect)
                    self.end_headers()
                    if body and not redirect:
                        self.wfile.write(body)
                        self.wfile.flush()
                    if pause:
                        release.wait(5)

            return Handler

        with mock.patch.object(fake, "_make_handler", side_effect=media_handler), \
                fake.FakeVenice() as api, tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            server = build_http_server(
                VeniceClient("test-fake-key", base_url=api.base_url), doc={}, media_dir=directory,
                public_url="https://mcp.example.test/mcp", issuer_url="https://auth.example.test",
                jwks_url="https://auth.example.test/jwks", audience="venice-api", scopes=["venice:mcp"],
                token_verifier=http_fixture.TestHTTPServer.StaticVerifier(),
            )
            app = http_fixture.TestHTTPServer._app(server)
            # Substitute only the outbound socket boundary. The production URL
            # validator, redirect policy, response parsing and media store run as
            # written. The fixed loopback test transport has no external endpoint.
            loopback = urllib.request.OpenerDirector()
            for handler in (urllib.request.HTTPHandler(), urllib.request.HTTPErrorProcessor(),
                            urllib.request.HTTPDefaultErrorHandler(), _egress.GuardedRedirectHandler()):
                loopback.add_handler(handler)
            opened = []

            class FixtureTransport:
                def open(self_, request, *, timeout):
                    self.assertEqual(request.full_url, _FIXTURE_URL)
                    self.assertEqual(timeout, 30)
                    response = loopback.open(api.base_url + "/media-fixture", timeout=0.5 if pause else 5)
                    opened.append(response)
                    return response

            async def exercise():
                import httpx2
                from mcp import Client
                from mcp.client.streamable_http import streamable_http_client

                url = "https://mcp.example.test/mcp"
                transport = httpx2.ASGITransport(app=app)
                async with (
                    server.session_manager.run(),
                    httpx2.AsyncClient(transport=transport, base_url=url,
                                       headers={"Authorization": "Bearer good-token"}) as http_client,
                    Client(streamable_http_client(url, http_client=http_client)) as client,
                ):
                    return await client.call_tool("venice_media_import", {"url": _FIXTURE_URL})

            try:
                with mock.patch.object(_egress, "build_https_opener", return_value=FixtureTransport()):
                    result = asyncio.run(exercise())
            finally:
                release.set()
            if expected_ok:
                self.assertFalse(result.is_error)
                self.assertEqual(result.structured_content["status"], "ok")
                self.assertEqual(len(result.structured_content["media"]), 1)
                self.assertEqual(result.structured_content["media"][0]["bytes"], len(body))
            else:
                self.assertTrue(result.is_error)
                self.assertEqual(len(result.content), 1)
                self.assertEqual(json.loads(result.content[0].text), _ERROR)
                self.assertEqual(result.structured_content, _ERROR)
            self.assertEqual(api.paths, ["/media-fixture"])
            self.assertFalse(api.requests[0]["has_auth"])
            for response in opened:
                self.assertTrue(response.closed)
            self.assertEqual(list((root / "tmp").iterdir()), [])
            blobs = list((root / "blobs").iterdir())
            if expected_ok:
                self.assertEqual(len(blobs), 1)
                self.assertEqual(blobs[0].read_bytes(), body)
            else:
                self.assertEqual(blobs, [])
            with contextlib.closing(sqlite3.connect(root / "media.sqlite3")) as db:
                self.assertEqual(db.execute("SELECT COUNT(*) FROM resources").fetchone(),
                                 (1 if expected_ok else 0,))
                self.assertEqual(db.execute("SELECT COUNT(*) FROM reservations").fetchone(), (0,))
