"""Remaining remote-media import failure cleanup cases (#270; truncation in #317)."""
import importlib.util
import unittest

from tests._remote_media_import_fixture import PNG, RemoteMediaImportFixture
from venice import remote_media


@unittest.skipUnless(importlib.util.find_spec("mcp"), "mcp SDK not installed (expected on Python 3.9)")
class TestRemoteMediaErrors(RemoteMediaImportFixture, unittest.TestCase):
    def test_disallowed_redirect_scheme_cleans_staging(self):
        self.import_case(body=b"", redirect="ftp://fixture.invalid/media.png")

    def test_oversized_declared_length_rejects_without_large_fixture(self):
        self.import_case(body=b"", length=remote_media.INPUT_MAX_BYTES["video"] + 1)

    def test_mismatched_media_content_type_releases_reservation_and_stage(self):
        self.import_case(mime="audio/mpeg")

    def test_body_read_timeout_discards_partial_stage_and_reservation(self):
        self.import_case(body=PNG[:8], length=len(PNG), pause=True)
