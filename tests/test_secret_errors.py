"""Secret CLI validation and no-echo contracts with inert, isolated fixtures (#267)."""
import contextlib
import errno
import hashlib
import io
import logging
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from venice import auth, cli, config


class TestSecretErrors(unittest.TestCase):
    _VALUE = "not-a-real-secret-fixture"

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.config_dir = self.root / "config"
        self.secret_file = self.config_dir / "secrets.json"
        for name, value in (
            ("CONFIG_DIR", self.config_dir), ("SECRETS_FILE", self.secret_file),
            ("CREDS_FILE", self.config_dir / "credentials"),
        ):
            patch = mock.patch.object(config, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        env = mock.patch.dict(os.environ, {
            "HOME": str(self.root), "XDG_CONFIG_HOME": str(self.root),
            "VENICE_API_KEY": "test-fake-key", "VENICE_EMBED_API_KEY": "",
        })
        env.start()
        self.addCleanup(env.stop)

    def invoke(self, *args, value=""):
        out, err, logged = io.StringIO(), io.StringIO(), io.StringIO()
        logger = logging.getLogger()
        handler = logging.StreamHandler(logged)
        previous_level = logger.level
        logger.addHandler(handler)
        logger.setLevel(logging.DEBUG)
        try:
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err), \
                    mock.patch.object(auth.sys.stdin, "isatty", return_value=True), \
                    mock.patch.object(auth.getpass, "getpass", return_value=value) as prompt:
                rc = cli.main(["secret", *args])
        finally:
            logger.removeHandler(handler)
            logger.setLevel(previous_level)
            handler.close()
        for channel in (out.getvalue(), err.getvalue(), logged.getvalue()):
            self.assertTrue(self._VALUE not in channel, "fixture secret value leaked")
            self.assertTrue("test-fake-key" not in channel, "placeholder API key leaked")
        return (rc, out.getvalue(), err.getvalue()), prompt

    def digest(self):
        # Compare only a disposable named-secret store digest, never print its bytes.
        return hashlib.sha256(self.secret_file.read_bytes()).digest()

    def populate(self):
        result, prompt = self.invoke("set", "fixture", value=self._VALUE)
        self.assertEqual(result, (0, "", (
            "Enter the secret value for 'fixture' (input is hidden).\n"
            f"Saved {len(self._VALUE)}-char secret 'fixture' to {self.secret_file} (mode 0600).\n"
        )))
        prompt.assert_called_once_with(prompt="secret 'fixture': ")
        self.assertEqual(self.secret_file.stat().st_mode & 0o777, 0o600)

    def test_empty_name_and_path_separators_reject_before_hidden_prompt(self):
        for name in ("", "  ", "folder/name", "folder\\name"):
            with self.subTest(name=name):
                result, prompt = self.invoke("set", name, value=self._VALUE)
                self.assertEqual(result, (1, "", (
                    "secret: secret name must be non-empty and use only letters, digits, '_', "
                    f"'.', or '-' (got {name.strip()!r})\n"
                )))
                prompt.assert_not_called()
                self.assertFalse(self.secret_file.exists())
                self.assertFalse(self.config_dir.exists())

    def test_empty_values_reject_without_creating_or_replacing_store(self):
        expected = (1, "", (
            "Enter the secret value for 'fixture' (input is hidden).\n"
            "secret: Refusing to save an empty secret.\n"
        ))
        for value in ("", " \t "):
            with self.subTest(value=value):
                result, prompt = self.invoke("set", "fixture", value=value)
                self.assertEqual(result, expected)
                prompt.assert_called_once_with(prompt="secret 'fixture': ")
                self.assertFalse(self.secret_file.exists())
        self.populate()
        before = self.digest()
        for value in ("", " \t "):
            result, _ = self.invoke("set", "fixture", value=value)
            self.assertEqual(result, expected)
            self.assertEqual(self.digest(), before)
        self.assertEqual(list(self.config_dir.iterdir()), [self.secret_file])

    def test_missing_remove_preserves_store_and_listing_is_lengths_only(self):
        result, _ = self.invoke("rm", "missing")
        self.assertEqual(result, (1, "", "secret: no secret named 'missing'\n"))
        self.assertFalse(self.secret_file.exists())
        self.populate()
        before = self.digest()
        result, _ = self.invoke("rm", "missing")
        self.assertEqual(result, (1, "", "secret: no secret named 'missing'\n"))
        self.assertEqual(self.digest(), before)
        result, _ = self.invoke("ls")
        self.assertEqual(result, (0, f"fixture  ({len(self._VALUE)} chars)\n", ""))

    def test_unreadable_store_list_warns_without_exposing_or_replacing_value(self):
        self.populate()
        before = self.digest()
        self.secret_file.chmod(0o000)
        try:
            if os.access(self.secret_file, os.R_OK):
                self.skipTest("filesystem user can read a mode-000 file")
            error = PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(self.secret_file))
            result, _ = self.invoke("ls")
            self.assertEqual(result, (0, "", (
                f"warning: ignoring unreadable {self.secret_file} ({error})\n"
                "no secrets stored (add one with `venice secret set <name>`).\n"
            )))
            self.assertEqual(self.secret_file.stat().st_mode & 0o777, 0o000)
        finally:
            self.secret_file.chmod(0o600)
        self.assertEqual(self.digest(), before)
        self.assertEqual(list(self.config_dir.iterdir()), [self.secret_file])
        result, _ = self.invoke("ls")
        self.assertEqual(result, (0, f"fixture  ({len(self._VALUE)} chars)\n", ""))
