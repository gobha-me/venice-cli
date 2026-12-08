"""Remote media transfer completeness regression (#317)."""
import importlib.util
import unittest

from tests._remote_media_import_fixture import PNG, RemoteMediaImportFixture


@unittest.skipUnless(importlib.util.find_spec("mcp"), "mcp SDK not installed (expected on Python 3.9)")
class TestRemoteMediaImportTruncation(RemoteMediaImportFixture, unittest.TestCase):
    def test_incomplete_declared_transfer_is_rejected_and_cleaned(self):
        self.import_case(length=len(PNG) + 10)

    def test_complete_declared_transfer_still_commits(self):
        self.import_case(expected_ok=True)

    def test_lengthless_transfer_still_commits(self):
        self.import_case(omit_length=True, expected_ok=True)
