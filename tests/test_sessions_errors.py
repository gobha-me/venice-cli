"""Exact CLI failure contracts for disposable session stores (#265)."""
import contextlib
import errno
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from venice import cli
from venice.commands import _session


class TestSessionsErrors(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.zone = self.root / "sessions"
        env = mock.patch.dict(os.environ, {
            "HOME": str(self.root), "XDG_CONFIG_HOME": str(self.root),
            "VENICE_SESSIONS_DIR": str(self.zone), "VENICE_API_KEY": "test-fake-key",
        })
        env.start()
        self.addCleanup(env.stop)
        previous = Path.cwd()
        os.chdir(self.root)
        self.addCleanup(os.chdir, previous)

    def invoke(self, *args, stdin=""):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err), \
                mock.patch.object(sys, "stdin", io.StringIO(stdin)):
            rc = cli.main(["sessions", *args])
        return rc, out.getvalue(), err.getvalue()

    def save(self, command="code"):
        session = _session.new_session(command, model="fixture-model", messages=[
            {"role": "user", "content": "fixture message"},
        ])
        return session, _session.save(session)

    def test_empty_store_has_exact_text_json_and_latest_send_error(self):
        self.assertEqual(self.invoke("ls"), (0, "", (
            "no saved sessions yet (start `venice chat` or `venice code`; "
            "auto-save is on unless --ephemeral).\n"
        )))
        self.assertEqual(self.invoke("ls", "--json"), (0, "[]\n", ""))
        self.assertEqual(self.invoke("send", "latest", "fixture"), (
            1, "", "sessions: no code session to steer (start `venice code`).\n",
        ))
        self.assertFalse(self.zone.exists())

    def test_show_send_and_rm_missing_id_leave_existing_session_intact(self):
        session, path = self.save()
        before = path.read_bytes()
        missing = "not-saved"
        self.assertEqual(self.invoke("show", missing), (
            1, "", f"sessions: no session {missing!r} in {self.zone}\n",
        ))
        self.assertEqual(self.invoke("send", missing, "fixture"), (
            1, "", f"sessions: no session named {missing!r}\n",
        ))
        self.assertEqual(self.invoke("rm", missing), (
            1, "", f"sessions: no session named {missing!r}\n",
        ))
        self.assertEqual(path.read_bytes(), before)
        self.assertEqual(list(self.zone.iterdir()), [path])
        self.assertEqual(json.loads(self.invoke("ls", "--json")[1])[0]["id"], session.id)

    def test_corrupt_files_are_reported_skipped_and_removable(self):
        self.zone.mkdir()
        bad = self.zone / "broken.json"
        bad.write_text("{", encoding="utf-8")
        malformed = self.zone / "wrong-shape.json"
        malformed.write_text("[]", encoding="utf-8")
        self.assertEqual(self.invoke("show", "broken"), (
            1, "", (f"sessions: invalid session JSON in {bad}: "
                    "Expecting property name enclosed in double quotes: line 1 column 2 (char 1)\n"),
        ))
        self.assertEqual(self.invoke("show", "wrong-shape"), (
            1, "", "sessions: session 'wrong-shape' is malformed (expected an envelope)\n",
        ))
        self.assertEqual(self.invoke("ls", "--json"), (0, "[]\n", ""))
        self.assertEqual(self.invoke("send", "latest", "fixture"), (
            1, "", "sessions: no code session to steer (start `venice code`).\n",
        ))
        self.assertEqual(bad.read_text(encoding="utf-8"), "{")
        self.assertEqual(malformed.read_text(encoding="utf-8"), "[]")
        valid, path = self.save()
        before = path.read_bytes()
        rc, out, err = self.invoke("ls", "--json")
        self.assertEqual((rc, err), (0, ""))
        self.assertEqual([row["id"] for row in json.loads(out)], [valid.id])
        for corrupt in (bad, malformed):
            with self.subTest(name=corrupt.stem):
                self.assertEqual(self.invoke("rm", corrupt.stem), (
                    0, "", f"removed session {corrupt.stem!r}.\n",
                ))
                self.assertFalse(corrupt.exists())
        self.assertEqual(path.read_bytes(), before)
        self.assertEqual(list(self.zone.iterdir()), [path])

    def test_rm_readonly_store_preserves_session_and_reports_os_error(self):
        session, path = self.save()
        before = path.read_bytes()
        original = self.zone.stat().st_mode & 0o777
        self.zone.chmod(0o500)
        try:
            if os.access(self.zone, os.W_OK):
                self.skipTest("filesystem user can write a read-only directory")
            expected = PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(path))
            self.assertEqual(self.invoke("rm", session.id), (
                1, "", f"sessions: cannot delete session {session.id!r}: {expected}\n",
            ))
            self.assertEqual(path.read_bytes(), before)
            self.assertEqual(list(self.zone.iterdir()), [path])
        finally:
            self.zone.chmod(original)

    def test_empty_steers_from_argument_or_stdin_never_create_mailbox(self):
        session, path = self.save()
        before = path.read_bytes()
        for message, stdin in (("", ""), (" \t\n", ""), ("-", ""), ("-", " \n\t")):
            with self.subTest(message=message, stdin=stdin):
                self.assertEqual(self.invoke("send", session.id, message, stdin=stdin), (
                    2, "", "sessions: empty steering message\n",
                ))
                self.assertEqual(path.read_bytes(), before)
                self.assertFalse((self.zone / session.id).exists())
                self.assertEqual(list(self.zone.iterdir()), [path])
