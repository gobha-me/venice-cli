"""PTY login failure contracts and offline/401 boundary with inert fixtures (#268)."""
import errno
import os
import stat
from unittest import mock

from tests import _venice_fake_server as fake
from tests.test_drive_cli import _DriveCase, needs_pty


@needs_pty
class TestLoginErrors(_DriveCase):
    server = False
    _DUMMY = "fixture-only-login-token"

    @property
    def credentials(self):
        # Metadata/existence only; never open this file in these tests.
        return self.home / ".config" / "venice" / "credentials"

    def assert_no_partial_credentials(self):
        self.assertFalse(self.credentials.exists())
        self.assertFalse(self.credentials.with_suffix(".tmp").exists())

    def assert_no_echo(self, driver, value):
        # send_secret keeps input out of failing-harness diagnostics; screen is
        # the actual terminal output, not our own writes to the child.
        self.assertTrue(value not in driver.screen, "fixture input was echoed")
        self.assertTrue(value not in driver.transcript, "fixture input entered transcript")

    def test_empty_key_rejected_before_creating_config(self):
        with self.cli("login", api_key=None) as driver:
            driver.expect("Input is hidden; it will not appear on screen.")
            driver.expect("API key: ")
            driver.send("")  # empty input contains no secret
            driver.expect("login failed: Refusing to save an empty key.")
            self.assertEqual(driver.wait(), 1)
        self.assert_no_partial_credentials()
        self.assertFalse(self.credentials.parent.exists())

    def test_key_with_internal_whitespace_is_rejected_without_echo(self):
        value = "fixture only login token"
        with self.cli("login", api_key=None) as driver:
            driver.expect("API key: ")
            driver.send_secret(value)
            driver.expect("login failed: Key contains whitespace; check what you pasted.")
            self.assertEqual(driver.wait(), 1)
        self.assert_no_echo(driver, value)
        self.assert_no_partial_credentials()
        self.assertFalse(self.credentials.parent.exists())

    def test_unwritable_config_parent_fails_without_echo_or_partial_file(self):
        parent = self.credentials.parent.parent
        parent.mkdir()
        original = stat.S_IMODE(parent.stat().st_mode)
        parent.chmod(0o500)
        try:
            if os.access(parent, os.W_OK):
                self.skipTest("filesystem user can write a read-only directory")
            with self.cli("login", api_key=None) as driver:
                driver.expect("API key: ")
                driver.send_secret(self._DUMMY)
                # The current CLI propagates the filesystem exception; pin its
                # process exit without making the traceback a required contract.
                error = PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(self.credentials.parent))
                driver.expect(str(error))
                self.assertEqual(driver.wait(), 1)
            self.assert_no_echo(driver, self._DUMMY)
            self.assert_no_partial_credentials()
            self.assertEqual(list(parent.iterdir()), [])
        finally:
            parent.chmod(original)

    def test_login_is_offline_and_subsequent_fake_401_does_not_alter_store(self):
        make_handler = fake._make_handler

        def rejecting_handler(api):
            base = make_handler(api)

            class RejectingHandler(base):
                def do_GET(self):
                    self._dispatch("GET")
                    self._send_json({"error": {"code": "UNAUTHORIZED", "message": "fixture rejection"}}, status=401)

            return RejectingHandler

        # Configure the repo's loopback fake to reject API authentication. Login
        # is deliberately a local write, not an API-key verification endpoint.
        with mock.patch.object(fake, "_make_handler", side_effect=rejecting_handler), fake.FakeVenice() as api:
            with self.cli("login", api_key=None, base_url=api.base_url) as driver:
                driver.expect("API key: ")
                driver.send_secret(self._DUMMY)
                driver.expect(f"Saved {len(self._DUMMY)}-char key to")
                self.assertEqual(driver.wait(), 0)
            self.assert_no_echo(driver, self._DUMMY)
            self.assertEqual(api.paths, [])
            self.assertTrue(self.credentials.exists())
            self.assertFalse(self.credentials.with_suffix(".tmp").exists())
            before = self.credentials.stat()
            self.assertEqual(stat.S_IMODE(before.st_mode), 0o600)
            # Pass an explicit inert env override for the read-only request; no
            # test needs to read the stored credentials to exercise a 401.
            result = self.run_cli("models", "--type", "text", api_key=self._DUMMY, base_url=api.base_url)
            self.assertTrue(self._DUMMY not in result.stdout + result.stderr, "fixture input was echoed")
            self.assertEqual((result.returncode, result.stdout), (2, ""))
            self.assertEqual(result.stderr, (
                f"models: API error: HTTP 401 from {api.base_url}/models [UNAUTHORIZED]\n"
                '  body: {"error": {"code": "UNAUTHORIZED", "message": "fixture rejection"}}\n'
            ))
            self.assertEqual(api.paths, ["/models"])
            self.assertTrue(api.requests[0]["has_auth"])
            after = self.credentials.stat()
            self.assertEqual((after.st_ino, after.st_size, after.st_mtime_ns, after.st_mode),
                             (before.st_ino, before.st_size, before.st_mtime_ns, before.st_mode))
            self.assertFalse(self.credentials.with_suffix(".tmp").exists())
