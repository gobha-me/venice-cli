"""Real CLI and filesystem regressions for sessions unhappy paths (#265)."""

import contextlib
import errno
import io
import json
import os
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from tests._venice_fake_server import FakeVenice
from venice import cli
from venice.commands import _session as sessions
from venice.commands._context_archive import ContextArchive

EMPTY_STORE = (
    "no saved sessions yet (start `venice chat` or `venice code`; "
    "auto-save is on unless --ephemeral).\n"
)
NO_CODE_SESSION = "sessions: no code session to steer (start `venice code`).\n"


class SessionsErrorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.api = FakeVenice().start()
        cls.addClassCleanup(cls.api.stop)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.store = self.root / "sessions"
        working_directory = self.root / "working-directory"
        working_directory.mkdir()
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(working_directory)
        env = {
            "HOME": str(self.root),
            "XDG_CONFIG_HOME": str(self.root / "config"),
            "VENICE_SESSIONS_DIR": str(self.store),
            "VENICE_API_KEY": "test-fake-key",
            "VENICE_BASE_URL": self.api.base_url,
        }
        isolated = mock.patch.dict(os.environ, env, clear=True)
        isolated.start()
        self.addCleanup(isolated.stop)
        self.addCleanup(lambda: self.assertEqual(self.api.paths, []))

    def _run(self, *args, stdin=""):
        out, err = io.StringIO(), io.StringIO()
        with (
            contextlib.redirect_stdout(out),
            contextlib.redirect_stderr(err),
            mock.patch.object(sys, "stdin", io.StringIO(stdin)),
        ):
            code = cli.main(["sessions", *args])
        return code, out.getvalue(), err.getvalue()

    def _saved(self, command="code"):
        session = sessions.new_session(
            command,
            model="fixture-model",
            messages=[{"role": "user", "content": "retain this conversation"}],
        )
        sessions.save(session)
        return session

    def _snapshot(self):
        if not self.store.exists():
            return None
        return {
            str(path.relative_to(self.store)): (
                stat.S_IMODE(path.stat().st_mode),
                path.read_bytes() if path.is_file() else None,
            )
            for path in self.store.rglob("*")
        }

    def test_latest_prefers_committed_session_over_newer_temporary_save(self):
        saved = self._saved()
        temporary = self.store / "newer.tmp"
        envelope = saved.to_envelope()
        envelope.update(id="newer", updated="9999-01-01T00:00:00+00:00")
        temporary.write_text(json.dumps(envelope), encoding="utf-8")
        before = self._snapshot()
        expected = [
            {
                "id": saved.id,
                "command": "code",
                "updated": saved.updated,
                "messages": 1,
                "model": "fixture-model",
                "pending": 0,
            }
        ]
        # An uncommitted but newer valid envelope must not displace the
        # last committed session in either discovery or latest selection.
        with self.subTest(action="ls"):
            code, out, err = self._run("ls", "--json")
            self.assertEqual(
                (code, json.loads(out), err, self._snapshot()),
                (0, expected, "", before),
            )
        with self.subTest(action="send"):
            result = self._run("send", "latest", "hello")
            mailbox = self.store / saved.id / "mailbox"
            messages = [(p.suffix, p.read_bytes()) for p in mailbox.glob("*")]
            remaining = {
                name: entry
                for name, entry in self._snapshot().items()
                if Path(name).parts[0] != saved.id
            }
            self.assertEqual(
                (result, messages, remaining),
                (
                    (
                        0,
                        "",
                        f"queued steering message for session {saved.id} (1 pending)\n",
                    ),
                    [(".msg", b"hello")],
                    before,
                ),
            )

    def test_rm_read_only_store_preserves_session_context_archive(self):
        saved = self._saved()
        archive = self.store / saved.id / "context_archive"
        archive.mkdir(parents=True)
        (archive / "retained.json").write_bytes(
            b'[{"role":"user","content":"retained"}]'
        )
        before = self._snapshot()
        original_mode = stat.S_IMODE(self.store.stat().st_mode)
        self.store.chmod(0o555)
        self.addCleanup(self.store.chmod, original_mode)
        self.assertFalse(os.access(self.store, os.W_OK), "fixture must deny writes")

        path = self.store / f"{saved.id}.json"
        denied = PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(path))
        # Neither the envelope nor archived conversation data can be lost
        # when deleting the envelope fails at the store directory boundary.
        self.assertEqual(
            (self._run("rm", saved.id), self._snapshot()),
            (
                (1, "", f"sessions: cannot delete session {saved.id!r}: {denied}\n"),
                before,
            ),
        )

    def test_missing_show_send_and_rm_do_not_create_a_store(self):
        expected = {
            "show": f"sessions: no session 'absent' in {self.store}\n",
            "send": "sessions: no session named 'absent'\n",
            "rm": "sessions: no session named 'absent'\n",
        }
        for action, message in expected.items():
            with self.subTest(action=action):
                args = (
                    (action, "absent", "hello")
                    if action == "send"
                    else (action, "absent")
                )
                self.assertEqual(self._run(*args), (1, "", message))
                self.assertFalse(self.store.exists())

    def test_missing_ids_preserve_an_unrelated_saved_session(self):
        self._saved()
        before = self._snapshot()
        for args, message in (
            (("show", "absent"), f"sessions: no session 'absent' in {self.store}\n"),
            (("send", "absent", "hello"), "sessions: no session named 'absent'\n"),
            (("rm", "absent"), "sessions: no session named 'absent'\n"),
        ):
            with self.subTest(args=args):
                self.assertEqual(self._run(*args), (1, "", message))
                self.assertEqual(self._snapshot(), before)

    def test_missing_session_with_regular_file_at_sidecar_path(self):
        self.store.mkdir()
        # A regular file sharing the id is not a session or an orphan mailbox.
        # In particular, rm must not treat any existing sidecar path as removable.
        (self.store / "absent").write_bytes(b"keep unrelated regular file")
        before = self._snapshot()
        for args, expected in (
            (
                ("show", "absent"),
                (1, "", f"sessions: no session 'absent' in {self.store}\n"),
            ),
            (
                ("send", "absent", "hello"),
                (1, "", "sessions: no session named 'absent'\n"),
            ),
            (("rm", "absent"), (1, "", "sessions: no session named 'absent'\n")),
            (("ls",), (0, "", EMPTY_STORE)),
            (("ls", "--json"), (0, "[]\n", "")),
            (("send", "latest", "hello"), (1, "", NO_CODE_SESSION)),
        ):
            with self.subTest(args=args):
                self.assertEqual(
                    (self._run(*args), self._snapshot()), (expected, before)
                )

    def test_empty_plain_listing_has_only_the_guidance_message(self):
        self.assertEqual(self._run("ls"), (0, "", EMPTY_STORE))
        self.assertFalse(self.store.exists())

    def test_empty_json_listing_is_an_empty_array_without_diagnostics(self):
        self.assertEqual(self._run("ls", "--json"), (0, "[]\n", ""))
        self.assertFalse(self.store.exists())

    def test_send_latest_with_no_sessions_does_not_create_a_mailbox(self):
        self.assertEqual(self._run("send", "latest", "hello"), (1, "", NO_CODE_SESSION))
        self.assertFalse(self.store.exists())

    def test_send_latest_with_only_chat_sessions_preserves_them(self):
        self._saved(command="chat")
        before = self._snapshot()
        self.assertEqual(self._run("send", "latest", "hello"), (1, "", NO_CODE_SESSION))
        self.assertEqual(self._snapshot(), before)

    def test_empty_message_for_named_chat_differs_from_missing_latest_target(self):
        saved = self._saved(command="chat")
        before = self._snapshot()
        # Explicit IDs can resolve chat sessions, even though latest is
        # code-only. Invalid text must not create a mailbox for either target.
        for target, expected in (
            (saved.id, (2, "", "sessions: empty steering message\n")),
            ("latest", (1, "", NO_CODE_SESSION)),
        ):
            for message, stdin in (("", ""), ("-", " \t\n")):
                with self.subTest(target=target, message=message):
                    self.assertEqual(
                        (
                            self._run("send", target, message, stdin=stdin),
                            self._snapshot(),
                        ),
                        (expected, before),
                    )

        # Once the explicitly named session is removed, the same empty
        # message must report a missing target rather than an empty message.
        self.assertEqual(
            (self._run("rm", saved.id), self._snapshot()),
            ((0, "", f"removed session '{saved.id}'.\n"), {}),
        )
        self.assertEqual(
            (self._run("send", saved.id, ""), self._snapshot()),
            ((1, "", f"sessions: no session named '{saved.id}'\n"), {}),
        )

    def test_utf16le_saved_envelope_is_corrupt_until_reencoded(self):
        saved = self._saved()
        path = self.store / f"{saved.id}.json"
        original = path.read_bytes()
        # A text editor can save valid JSON in UTF-16LE without a BOM. The
        # store uses UTF-8, so the embedded NUL after the opening brace must
        # be reported as invalid JSON, not auto-detected as another encoding.
        path.write_bytes(original.decode("utf-8").encode("utf-16-le"))
        before = self._snapshot()
        invalid = (
            1,
            "",
            (
                f"sessions: invalid session JSON in {path}: "
                "Expecting property name enclosed in double quotes: "
                "line 1 column 2 (char 1)\n"
            ),
        )

        for args, expected in (
            (("show", saved.id), invalid),
            (("ls",), (0, "", EMPTY_STORE)),
            (("ls", "--json"), (0, "[]\n", "")),
            (("send", "latest", "hello"), (1, "", NO_CODE_SESSION)),
            (("send", saved.id, "hello"), invalid),
        ):
            with self.subTest(args=args):
                self.assertEqual(
                    (self._run_sessions_process(*args), self._snapshot()),
                    (expected, before),
                )

        path.write_bytes(original)
        repaired = self._snapshot()
        self.assertEqual(
            (self._run("send", "latest", ""), self._snapshot()),
            ((2, "", "sessions: empty steering message\n"), repaired),
        )
        self.assertEqual(
            (self._run("rm", saved.id), self._snapshot()),
            ((0, "", f"removed session '{saved.id}'.\n"), {}),
        )
        self.assertEqual(
            (self._run("show", saved.id), self._snapshot()),
            ((1, "", f"sessions: no session '{saved.id}' in {self.store}\n"), {}),
        )

    def test_show_invalid_json_reports_the_error_without_changing_the_file(self):
        self.store.mkdir()
        path = self.store / "broken.json"
        for payload, diagnostic in (
            ("", "Expecting value: line 1 column 1 (char 0)"),
            (
                "{",
                "Expecting property name enclosed in double quotes: line 1 column 2 (char 1)",
            ),
            ('{"truncated":', "Expecting value: line 1 column 14 (char 13)"),
        ):
            with self.subTest(payload=payload):
                path.write_text(payload, encoding="utf-8")
                before = self._snapshot()
                self.assertEqual(
                    self._run("show", "broken"),
                    (
                        1,
                        "",
                        f"sessions: invalid session JSON in {path}: {diagnostic}\n",
                    ),
                )
                self.assertEqual(self._snapshot(), before)

    def test_whitespace_only_session_rejects_stdin_steer_before_reading_input(self):
        self.store.mkdir()
        path = self.store / "broken.json"
        # Whitespace-only JSON is not an empty transcript. Resolve the corrupt
        # target before consuming input from a caller that may still be writing.
        path.write_bytes(b" \n\t")
        before = self._snapshot()
        diagnostic = (
            f"sessions: invalid session JSON in {path}: "
            "Expecting value: line 2 column 2 (char 3)\n"
        )
        with self.subTest(action="show"):
            self.assertEqual(self._run("show", "broken"), (1, "", diagnostic))
        with self.subTest(action="list"):
            self.assertEqual(self._run("ls", "--json"), (0, "[]\n", ""))
        for target, expected in (
            ("latest", NO_CODE_SESSION),
            ("broken", diagnostic),
        ):
            with self.subTest(target=target, check="diagnostic and stdin"):
                self.assertEqual(
                    self._run_with_unconsumed_stdin("send", target, "-"),
                    ((1, "", expected), "keep this input\nnext line\n"),
                )
            with self.subTest(target=target, check="store"):
                self.assertEqual(self._snapshot(), before)

    def test_trailing_comma_in_transcript_is_not_a_saved_session(self):
        self.store.mkdir()
        path = self.store / "broken.json"
        # A complete message followed by a dangling comma is not valid JSON.
        # Listing must not silently recover a usable session from the fragment.
        path.write_bytes(
            b'{"command":"code","messages":[{"role":"user","content":"hello"},]}'
        )
        before = self._snapshot()
        diagnostic = (
            f"sessions: invalid session JSON in {path}: "
            "Expecting value: line 1 column 65 (char 64)\n"
        )
        for args, expected in (
            (("show", "broken"), (1, "", diagnostic)),
            (("ls",), (0, "", EMPTY_STORE)),
            (("ls", "--json"), (0, "[]\n", "")),
            (("send", "latest", "hello"), (1, "", NO_CODE_SESSION)),
            (("send", "broken", "hello"), (1, "", diagnostic)),
        ):
            with self.subTest(args=args):
                self.assertEqual(
                    (self._run(*args), self._snapshot()), (expected, before)
                )

        for expected in (
            (0, "", "removed session 'broken'.\n"),
            (1, "", "sessions: no session named 'broken'\n"),
        ):
            with self.subTest(expected=expected):
                self.assertEqual(
                    (self._run("rm", "broken"), self._snapshot()), (expected, {})
                )

    def test_show_non_object_json_reports_a_malformed_envelope(self):
        self.store.mkdir()
        path = self.store / "broken.json"
        for payload in ("null", "[]", '"not an envelope"'):
            with self.subTest(payload=payload):
                path.write_text(payload, encoding="utf-8")
                before = self._snapshot()
                self.assertEqual(
                    self._run("show", "broken"),
                    (
                        1,
                        "",
                        "sessions: session 'broken' is malformed (expected an envelope)\n",
                    ),
                )
                self.assertEqual(self._snapshot(), before)

    def test_json_object_without_session_fields_is_not_an_empty_transcript(self):
        self.store.mkdir()
        path = self.store / "broken.json"
        stamp = "2026-01-01T00:00:00+00:00"
        metadata = {"command": "code", "created": stamp, "updated": stamp}
        invalid = (
            1,
            "",
            "sessions: session 'broken' is malformed (expected an envelope)\n",
        )

        # Like imported envelopes, saved envelopes must have either a session
        # marker or transcript field. Unrelated JSON and a metadata-only fragment
        # must not become empty conversations merely because they parse as dicts.
        for document in ({}, metadata):
            path.write_text(json.dumps(document), encoding="utf-8")
            for args, expected in (
                (("show", "broken"), invalid),
                (("ls",), (0, "", EMPTY_STORE)),
                (("ls", "--json"), (0, "[]\n", "")),
                (("send", "latest", "hello"), (1, "", NO_CODE_SESSION)),
                (("send", "broken", "hello"), invalid),
            ):
                before = self._snapshot()
                with self.subTest(document=document, args=args):
                    self.assertEqual(
                        (self._run(*args), self._snapshot()), (expected, before)
                    )
            with self.subTest(document=document, action="rm"):
                self.assertEqual(
                    (self._run("rm", "broken"), self._snapshot()),
                    ((0, "", "removed session 'broken'.\n"), {}),
                )

        # Adding an explicit empty transcript makes this a legitimate legacy
        # envelope even without the newer version marker. Latest must resolve it.
        path.write_text(json.dumps(dict(metadata, messages=[])), encoding="utf-8")
        before = self._snapshot()
        code, out, err = self._run("ls", "--json")
        self.assertEqual(
            (code, json.loads(out), err, self._snapshot()),
            (
                0,
                [
                    {
                        "id": "broken",
                        "command": "code",
                        "updated": stamp,
                        "messages": 0,
                        "model": None,
                        "pending": 0,
                    }
                ],
                "",
                before,
            ),
        )
        self.assertEqual(
            (self._run("send", "latest", ""), self._snapshot()),
            ((2, "", "sessions: empty steering message\n"), before),
        )

    def test_corrupt_only_store_lists_as_empty_and_preserves_bad_bytes(self):
        self.store.mkdir()
        (self.store / "broken.json").write_bytes(b'{"unfinished":')
        before = self._snapshot()
        self.assertEqual(self._run("ls"), (0, "", EMPTY_STORE))
        self.assertEqual(self._run("ls", "--json"), (0, "[]\n", ""))
        self.assertEqual(self._snapshot(), before)

    def test_mixed_store_lists_only_the_valid_session_without_repairing_corruption(
        self,
    ):
        saved = self._saved()
        (self.store / "broken.json").write_bytes(b'{"unfinished":')
        before = self._snapshot()
        code, out, err = self._run("ls", "--json")
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(
            json.loads(out),
            [
                {
                    "id": saved.id,
                    "command": saved.command,
                    "updated": saved.updated,
                    "messages": len(saved.messages),
                    "model": saved.model,
                    "pending": 0,
                }
            ],
        )
        self.assertEqual(self._snapshot(), before)

    def test_rm_corrupt_session_removes_only_the_requested_bad_file(self):
        self._saved()
        broken = self.store / "broken.json"
        broken.write_bytes(b'{"unfinished":')
        expected = self._snapshot()
        del expected["broken.json"]
        self.assertEqual(
            self._run("rm", "broken"), (0, "", "removed session 'broken'.\n")
        )
        self.assertFalse(broken.exists())
        self.assertEqual(self._snapshot(), expected)

    def test_removing_last_valid_session_leaves_corrupt_only_store(self):
        saved = self._saved()
        broken = self.store / "broken.json"
        broken.write_bytes(b'{"unfinished":')
        expected = {
            broken.name: (stat.S_IMODE(broken.stat().st_mode), broken.read_bytes())
        }
        mailbox = self.store / saved.id / "mailbox"
        mailbox.mkdir(parents=True)
        (mailbox / "20260101T000000.000000-abcdef.msg").write_bytes(
            b"remove with session"
        )

        self.assertEqual(
            (self._run("rm", saved.id), self._snapshot()),
            ((0, "", f"removed session '{saved.id}'.\n"), expected),
        )
        # The remaining corrupt file must not be mistaken for a saved session,
        # and neither a stale ID nor latest may recreate the removed mailbox.
        for args, result in (
            (("ls",), (0, "", EMPTY_STORE)),
            (("ls", "--json"), (0, "[]\n", "")),
            (
                ("show", saved.id),
                (1, "", f"sessions: no session '{saved.id}' in {self.store}\n"),
            ),
            (
                ("send", saved.id, "hello"),
                (1, "", f"sessions: no session named '{saved.id}'\n"),
            ),
            (("send", "latest", "hello"), (1, "", NO_CODE_SESSION)),
            (
                ("rm", saved.id),
                (1, "", f"sessions: no session named '{saved.id}'\n"),
            ),
        ):
            with self.subTest(args=args):
                self.assertEqual(
                    (self._run(*args), self._snapshot()), (result, expected)
                )

    def test_failed_then_successful_rm_keeps_remaining_session_and_rejects_stale_id(
        self,
    ):
        older = self._saved()
        newest = self._saved()
        # Give latest an unambiguous ordering independent of save timing.
        for session, updated in (
            (older, "2026-01-01T00:00:00+00:00"),
            (newest, "2026-01-02T00:00:00+00:00"),
        ):
            envelope = session.to_envelope()
            envelope["updated"] = updated
            (self.store / f"{session.id}.json").write_text(
                json.dumps(envelope), encoding="utf-8"
            )
            mailbox = self.store / session.id / "mailbox"
            mailbox.mkdir(parents=True)
            (mailbox / "20260101T000000.000000-abcdef.msg").write_bytes(
                session.id.encode("ascii")
            )

        before = self._snapshot()
        original_mode = stat.S_IMODE(self.store.stat().st_mode)
        denied = PermissionError(
            errno.EACCES,
            os.strerror(errno.EACCES),
            str(self.store / f"{newest.id}.json"),
        )
        self.store.chmod(0o555)
        try:
            self.assertFalse(os.access(self.store, os.W_OK))
            self.assertEqual(
                self._run("rm", newest.id),
                (1, "", f"sessions: cannot delete session {newest.id!r}: {denied}\n"),
            )
            self.assertEqual(self._snapshot(), before)
        finally:
            self.store.chmod(original_mode)

        remaining = {
            name: entry
            for name, entry in before.items()
            if Path(name).parts[0] not in (newest.id, f"{newest.id}.json")
        }
        self.assertEqual(
            (self._run("rm", newest.id), self._snapshot()),
            ((0, "", f"removed session {newest.id!r}.\n"), remaining),
        )
        for args, expected in (
            (
                ("show", newest.id),
                (1, "", f"sessions: no session {newest.id!r} in {self.store}\n"),
            ),
            (
                ("send", newest.id, ""),
                (1, "", f"sessions: no session named {newest.id!r}\n"),
            ),
            (
                ("rm", newest.id),
                (1, "", f"sessions: no session named {newest.id!r}\n"),
            ),
            (
                ("send", "latest", ""),
                (2, "", "sessions: empty steering message\n"),
            ),
        ):
            with self.subTest(args=args):
                self.assertEqual(
                    (self._run(*args), self._snapshot()), (expected, remaining)
                )

        # latest must now resolve to the remaining conversation, not the deleted
        # id. Its original queued message must survive the failed operations.
        mailbox = self.store / older.id / "mailbox"
        self.assertEqual(
            self._run("send", "latest", "follow up"),
            (0, "", f"queued steering message for session {older.id} (2 pending)\n"),
        )
        self.assertEqual(
            sorted(path.read_bytes() for path in mailbox.glob("*.msg")),
            sorted([older.id.encode("ascii"), b"follow up"]),
        )
        self.assertFalse((self.store / newest.id).exists())

    def _assert_empty_message_rejected(self, text, *, stdin=""):
        saved = self._saved()
        before = self._snapshot()
        self.assertEqual(
            self._run("send", saved.id, text, stdin=stdin),
            (2, "", "sessions: empty steering message\n"),
        )
        self.assertEqual(self._snapshot(), before)
        self.assertFalse((self.store / saved.id).exists())

    def test_send_empty_argument_does_not_create_a_mailbox(self):
        self._assert_empty_message_rejected("")

    def test_send_whitespace_does_not_create_a_mailbox(self):
        self._assert_empty_message_rejected(" \t\n ")

    def test_send_empty_stdin_does_not_create_a_mailbox(self):
        self._assert_empty_message_rejected("-")

    def test_send_whitespace_stdin_does_not_create_a_mailbox(self):
        self._assert_empty_message_rejected("-", stdin=" \t\n ")

    def test_empty_steer_preserves_inflight_message_and_pending_count(self):
        saved = self._saved()
        mailbox = self.store / saved.id / "mailbox"
        mailbox.mkdir(parents=True, mode=0o700)
        mailbox.parent.chmod(0o700)
        # A writer has staged a message, but has not committed the .msg file.
        # Even a complete-looking temporary payload is not pending yet.
        (mailbox / "20260101T000000.000000-abcdef.tmp").write_bytes(b"in flight")
        (mailbox / "not-a-message.msg").mkdir()
        before = self._snapshot()
        listing = f"{saved.id}  [code]  {saved.updated}  1 msgs  fixture-model"

        for target, message, stdin in (
            (saved.id, "", ""),
            ("latest", "-", " \t\n"),
        ):
            with self.subTest(target=target, check="rejection"):
                self.assertEqual(
                    (self._run("send", target, message, stdin=stdin), self._snapshot()),
                    ((2, "", "sessions: empty steering message\n"), before),
                )
            with self.subTest(target=target, check="pending count"):
                self.assertEqual(
                    (self._run("ls"), self._snapshot()),
                    ((0, listing + "\n", ""), before),
                )

        # A successful retry must count only the newly committed steer and
        # must not delete, deliver, or change the other writer's staged file.
        result = self._run("send", "latest", "retry")
        after = self._snapshot()
        added = [
            (Path(name).parent, Path(name).suffix, entry)
            for name, entry in after.items()
            if name not in before
        ]
        self.assertEqual(
            (result, {name: after.get(name) for name in before}, added),
            (
                (
                    0,
                    "",
                    f"queued steering message for session {saved.id} (1 pending)\n",
                ),
                before,
                [(mailbox.relative_to(self.store), ".msg", (0o600, b"retry"))],
            ),
        )
        self.assertEqual(
            (self._run("ls"), self._snapshot()),
            ((0, listing + "  (1 pending)\n", ""), after),
        )

    def test_empty_steer_preserves_non_message_directory_in_mailbox(self):
        saved = self._saved()
        mailbox = self.store / saved.id / "mailbox"
        mailbox.mkdir(parents=True)
        # Only committed regular message files count as pending. A directory
        # with the same suffix may contain unrelated manual backup data.
        queued = mailbox / "20260101T000000.000000-abcdef.msg"
        queued.write_bytes(b"retain queued message")
        backup = mailbox / "20260101T000001.000000-abcdef.msg"
        backup.mkdir()
        (backup / "notes.txt").write_bytes(b"retain backup data")
        before = self._snapshot()
        expected_listing = [
            {
                "id": saved.id,
                "command": "code",
                "updated": saved.updated,
                "messages": 1,
                "model": "fixture-model",
                "pending": 1,
            }
        ]

        for target in (saved.id, "latest"):
            with self.subTest(target=target):
                self.assertEqual(
                    (self._run("send", target, "-", stdin=" \t\n"), self._snapshot()),
                    ((2, "", "sessions: empty steering message\n"), before),
                )
                code, out, err = self._run("ls", "--json")
                self.assertEqual(
                    (code, json.loads(out), err, self._snapshot()),
                    (0, expected_listing, "", before),
                )

    def test_send_read_only_store_reports_permission_error_without_partial_mailbox(
        self,
    ):
        saved = self._saved()
        before = self._snapshot()
        original_mode = stat.S_IMODE(self.store.stat().st_mode)
        self.store.chmod(0o555)
        try:
            self.assertFalse(
                os.access(self.store, os.W_OK), "fixture must really deny writes"
            )
            sidecar = self.store / saved.id
            denied = PermissionError(
                errno.EACCES, os.strerror(errno.EACCES), str(sidecar)
            )
            self.assertEqual(
                self._run("send", saved.id, "valid steering message"),
                (1, "", f"sessions: could not queue message: {denied}\n"),
            )
            self.assertEqual(self._snapshot(), before)
            self.assertFalse(sidecar.exists())
        finally:
            self.store.chmod(original_mode)

    def test_empty_steer_to_read_only_store_without_mailbox(self):
        saved = self._saved()
        original_mode = stat.S_IMODE(self.store.stat().st_mode)
        self.store.chmod(0o555)
        try:
            self.assertFalse(os.access(self.store, os.W_OK), "fixture must deny writes")
            before = self._snapshot()
            # An empty message must be rejected before the first mailbox write
            # is attempted, even when the write itself would fail.
            for target in (saved.id, "latest"):
                for message, stdin in (("", ""), ("-", " \t\n")):
                    with self.subTest(target=target, message=message):
                        self.assertEqual(
                            (
                                self._run("send", target, message, stdin=stdin),
                                self._snapshot(),
                                stat.S_IMODE(self.store.stat().st_mode),
                            ),
                            (
                                (2, "", "sessions: empty steering message\n"),
                                before,
                                0o555,
                            ),
                        )
            denied = PermissionError(
                errno.EACCES, os.strerror(errno.EACCES), str(self.store / saved.id)
            )
            self.assertEqual(
                (
                    self._run("send", saved.id, "nonempty"),
                    self._snapshot(),
                    stat.S_IMODE(self.store.stat().st_mode),
                ),
                (
                    (1, "", f"sessions: could not queue message: {denied}\n"),
                    before,
                    0o555,
                ),
            )
        finally:
            self.store.chmod(original_mode)

    def test_rm_read_only_store_reports_permission_error_and_preserves_session(self):
        saved = self._saved()
        self.assertEqual(self._run("send", saved.id, "keep this queued")[0], 0)
        before = self._snapshot()
        original_mode = stat.S_IMODE(self.store.stat().st_mode)
        self.store.chmod(0o555)
        try:
            self.assertFalse(
                os.access(self.store, os.W_OK), "fixture must really deny writes"
            )
            path = self.store / f"{saved.id}.json"
            denied = PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(path))
            self.assertEqual(
                self._run("rm", saved.id),
                (1, "", f"sessions: cannot delete session '{saved.id}': {denied}\n"),
            )
            self.assertEqual(self._snapshot(), before)
        finally:
            self.store.chmod(original_mode)

    def test_rm_writable_store_under_read_only_parent(self):
        self._saved(command="chat")
        remaining = self._snapshot()
        saved = self._saved()
        mailbox = self.store / saved.id / "mailbox"
        mailbox.mkdir(parents=True)
        (mailbox / "20260101T000000.000000-abcdef.msg").write_bytes(
            b"remove with session"
        )
        original_mode = stat.S_IMODE(self.root.stat().st_mode)
        self.root.chmod(0o500)
        try:
            self.assertFalse(os.access(self.root, os.W_OK))
            self.assertTrue(os.access(self.store, os.W_OK))
            # Unlinking entries in the store requires store-directory write
            # access, not write access to its parent. Contrast with read-only
            # store tests: a writable store remains removable in this case.
            self.assertEqual(
                (
                    self._run("rm", saved.id),
                    self._snapshot(),
                    stat.S_IMODE(self.root.stat().st_mode),
                ),
                ((0, "", f"removed session '{saved.id}'.\n"), remaining, 0o500),
            )
        finally:
            self.root.chmod(original_mode)

    def test_send_latest_with_only_corrupt_sessions_preserves_bytes_without_mailbox(
        self,
    ):
        self.store.mkdir()
        path = self.store / "broken.json"
        payload = b'{"unfinished":'
        path.write_bytes(payload)
        before = self._snapshot()
        self.assertEqual(self._run("send", "latest", "hello"), (1, "", NO_CODE_SESSION))
        self.assertEqual(path.read_bytes(), payload)
        self.assertEqual(self._snapshot(), before)
        self.assertEqual(sorted(p.name for p in self.store.iterdir()), ["broken.json"])

    def test_send_by_id_rejects_corrupt_json_without_creating_a_mailbox(self):
        self._saved()
        path = self.store / "broken.json"
        path.write_bytes(b'{"messages":')
        before = self._snapshot()
        message = (
            f"sessions: invalid session JSON in {path}: "
            "Expecting value: line 1 column 13 (char 12)\n"
        )

        result = self._run("send", "broken", "hello")

        with self.subTest(check="diagnostic"):
            self.assertEqual(result, (1, "", message))
        with self.subTest(check="store contents"):
            self.assertEqual(self._snapshot(), before)

    def test_invalid_message_envelope_is_reported_by_show_and_skipped_by_discovery(
        self,
    ):
        self.store.mkdir()
        path = self.store / "broken.json"
        path.write_text(
            json.dumps({"command": "code", "messages": [{"content": "no role"}]}),
            encoding="utf-8",
        )
        before = self._snapshot()

        for args, expected in (
            (
                ("show", "broken"),
                (
                    1,
                    "",
                    "sessions: transcript must be a JSON list of message objects\n",
                ),
            ),
            (("ls", "--json"), (0, "[]\n", "")),
            (("send", "latest", "hello"), (1, "", NO_CODE_SESSION)),
        ):
            with self.subTest(args=args):
                self.assertEqual(
                    (self._run(*args), self._snapshot()), (expected, before)
                )

    def test_send_latest_with_empty_stdin_preserves_queued_steers(self):
        saved = self._saved()
        mailbox = self.store / saved.id / "mailbox"
        mailbox.mkdir(parents=True)
        (mailbox / "20260101T000000.000000-abcdef.msg").write_bytes(b"keep this queued")
        before = self._snapshot()

        self.assertEqual(
            (self._run("send", "latest", "-", stdin=" \t\n"), self._snapshot()),
            ((2, "", "sessions: empty steering message\n"), before),
        )

    def test_existing_empty_store_lists_as_empty_and_has_no_latest_target(self):
        self.store.mkdir()

        for args, expected in (
            (("ls",), (0, "", EMPTY_STORE)),
            (("ls", "--json"), (0, "[]\n", "")),
            (("send", "latest", "hello"), (1, "", NO_CODE_SESSION)),
        ):
            with self.subTest(args=args):
                self.assertEqual((self._run(*args), self._snapshot()), (expected, {}))

    def test_show_invalid_utf8_reports_corrupt_json_and_preserves_bytes(self):
        self.store.mkdir()
        path = self.store / "broken.json"
        path.write_bytes(b"\xff")
        before = self._snapshot()
        message = (
            f"sessions: invalid session JSON in {path}: "
            "'utf-8' codec can't decode byte 0xff in position 0: invalid start byte\n"
        )

        with self.subTest(check="diagnostic"):
            self.assertEqual(self._run("show", "broken"), (1, "", message))
        self.assertEqual(self._snapshot(), before)

    def test_discovery_skips_session_with_invalid_utf8_without_rewriting_it(self):
        self.store.mkdir()
        (self.store / "broken.json").write_bytes(
            b'{"command":"code","messages":[{"role":"user","content":"\xff"}]}'
        )
        before = self._snapshot()

        for args, expected in (
            (("ls", "--json"), (0, "[]\n", "")),
            (("send", "latest", "hello"), (1, "", NO_CODE_SESSION)),
        ):
            with self.subTest(args=args):
                self.assertEqual(
                    (self._run(*args), self._snapshot()), (expected, before)
                )

    def test_send_latest_skips_newer_corrupt_session_and_queues_for_valid_session(self):
        saved = self._saved()
        (self.store / "broken.json").write_text(
            json.dumps(
                {
                    "command": "code",
                    "updated": "9999-01-01T00:00:00+00:00",
                    "messages": [{"content": "missing role"}],
                }
            ),
            encoding="utf-8",
        )
        before = self._snapshot()

        self.assertEqual(
            self._run("send", "latest", "queue for the valid session"),
            (0, "", f"queued steering message for session {saved.id} (1 pending)\n"),
        )
        mailbox = self.store / saved.id / "mailbox"
        self.assertEqual(
            [(path.suffix, path.read_bytes()) for path in mailbox.iterdir()],
            [(".msg", b"queue for the valid session")],
        )
        self.assertEqual(
            {
                name: entry
                for name, entry in self._snapshot().items()
                if Path(name).parts[0] != saved.id
            },
            before,
        )

    def test_show_unreadable_session_reports_permission_error_and_preserves_file(self):
        saved = self._saved()
        path = self.store / f"{saved.id}.json"
        before = self._snapshot()
        original_mode = stat.S_IMODE(path.stat().st_mode)
        path.chmod(0)
        try:
            self.assertFalse(os.access(path, os.R_OK), "fixture must really deny reads")
            result = self._run("show", saved.id)
        finally:
            path.chmod(original_mode)

        denied = PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(path))
        self.assertEqual(
            result, (1, "", f"sessions: cannot read session {path}: {denied}\n")
        )
        self.assertEqual(self._snapshot(), before)

    def test_rm_read_only_store_does_not_claim_orphaned_mailbox_was_removed(self):
        sidecar = self.store / "orphan"
        mailbox = sidecar / "mailbox"
        mailbox.mkdir(parents=True)
        (mailbox / "20260101T000000.000000-abcdef.msg").write_bytes(b"keep this queued")
        before = self._snapshot()
        original_mode = stat.S_IMODE(self.store.stat().st_mode)
        self.store.chmod(0o555)
        self.addCleanup(self.store.chmod, original_mode)
        self.assertFalse(
            os.access(self.store, os.W_OK), "fixture must really deny writes"
        )

        result = self._run("rm", "orphan")

        denied = PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(sidecar))
        with self.subTest(check="diagnostic"):
            self.assertEqual(
                result, (1, "", f"sessions: cannot delete session 'orphan': {denied}\n")
            )
        with self.subTest(check="store contents"):
            self.assertEqual(self._snapshot(), before)

    def test_directory_at_session_path_is_preserved_by_show_send_and_rm(self):
        self._saved()
        path = self.store / "blocked.json"
        path.mkdir()
        (path / "keep.txt").write_bytes(b"retain this file")
        before = self._snapshot()
        is_directory = IsADirectoryError(
            errno.EISDIR, os.strerror(errno.EISDIR), str(path)
        )

        for args, diagnostic in (
            (("show", "blocked"), f"sessions: no session 'blocked' in {self.store}\n"),
            (("send", "blocked", "hello"), "sessions: no session named 'blocked'\n"),
            (
                ("rm", "blocked"),
                f"sessions: cannot delete session 'blocked': {is_directory}\n",
            ),
        ):
            with self.subTest(args=args):
                self.assertEqual(
                    (self._run(*args), self._snapshot()), ((1, "", diagnostic), before)
                )

    def test_writable_orphaned_mailbox_is_only_removed_by_rm(self):
        saved = self._saved()
        mailbox = self.store / "orphan" / "mailbox"
        mailbox.mkdir(parents=True)
        (mailbox / "20260101T000000.000000-abcdef.msg").write_bytes(b"keep until rm")
        before = self._snapshot()

        for args, diagnostic in (
            (("show", "orphan"), f"sessions: no session 'orphan' in {self.store}\n"),
            (("send", "orphan", "hello"), "sessions: no session named 'orphan'\n"),
        ):
            with self.subTest(args=args):
                self.assertEqual(
                    (self._run(*args), self._snapshot()), ((1, "", diagnostic), before)
                )

        saved_name = f"{saved.id}.json"
        self.assertEqual(
            (self._run("rm", "orphan"), self._snapshot()),
            ((0, "", "removed session 'orphan'.\n"), {saved_name: before[saved_name]}),
        )

    def test_send_preserves_file_blocking_mailbox_creation(self):
        saved = self._saved()
        mailbox = self.store / saved.id / "mailbox"
        mailbox.parent.mkdir()
        mailbox.write_bytes(b"retain the file occupying the mailbox path")
        before = self._snapshot()
        collision = FileExistsError(
            errno.EEXIST, os.strerror(errno.EEXIST), str(mailbox)
        )

        self.assertEqual(
            (self._run("send", saved.id, "hello"), self._snapshot()),
            ((1, "", f"sessions: could not queue message: {collision}\n"), before),
        )

    def test_rm_corrupt_session_removes_its_mailbox_and_preserves_other_steers(self):
        saved = self._saved()
        other_mailbox = self.store / saved.id / "mailbox"
        other_mailbox.mkdir(parents=True)
        message_name = "20260101T000000.000000-abcdef.msg"
        (other_mailbox / message_name).write_bytes(b"keep this queued")
        expected = self._snapshot()

        (self.store / "broken.json").write_bytes(b'{"unfinished":')
        broken_mailbox = self.store / "broken" / "mailbox"
        broken_mailbox.mkdir(parents=True)
        (broken_mailbox / message_name).write_bytes(b"remove this with the session")

        self.assertEqual(
            (self._run("rm", "broken"), self._snapshot()),
            ((0, "", "removed session 'broken'.\n"), expected),
        )
        self.assertEqual(
            (self._run("rm", "broken"), self._snapshot()),
            ((1, "", "sessions: no session named 'broken'\n"), expected),
        )

    def test_send_by_id_rejects_valid_json_with_invalid_session_shape(self):
        self.store.mkdir()
        for session_id, payload, diagnostic in (
            ("array", b"[]", "session 'array' is malformed (expected an envelope)"),
            (
                "missing-role",
                b'{"command":"code","messages":[{"content":"no role"}]}',
                "transcript must be a JSON list of message objects",
            ),
        ):
            with self.subTest(session_id=session_id):
                (self.store / f"{session_id}.json").write_bytes(payload)
                before = self._snapshot()
                self.assertEqual(
                    (self._run("send", session_id, "hello"), self._snapshot()),
                    ((1, "", f"sessions: {diagnostic}\n"), before),
                )

    def test_send_by_id_uses_saved_session_when_caller_file_has_same_name(self):
        saved = self._saved()
        caller_file = Path(saved.id)
        caller_file.write_bytes(b"[")
        envelope = self.store / f"{saved.id}.json"
        original_envelope = envelope.read_bytes()

        result = self._run("send", saved.id, "queue for the saved session")
        mailbox = self.store / saved.id / "mailbox"
        entries = [(path.suffix, path.read_bytes()) for path in mailbox.glob("*")]
        self.assertEqual(
            (result, entries, caller_file.read_bytes(), envelope.read_bytes()),
            (
                (
                    0,
                    "",
                    f"queued steering message for session {saved.id} (1 pending)\n",
                ),
                [(".msg", b"queue for the saved session")],
                b"[",
                original_envelope,
            ),
        )

    def test_rm_read_only_store_preserves_corrupt_session_and_its_mailbox(self):
        path = self.store / "broken.json"
        mailbox = self.store / "broken" / "mailbox"
        mailbox.mkdir(parents=True)
        path.write_bytes(b'{"unfinished":')
        (mailbox / "20260101T000000.000000-abcdef.msg").write_bytes(b"keep this queued")
        before = self._snapshot()
        original_mode = stat.S_IMODE(self.store.stat().st_mode)
        self.store.chmod(0o555)
        self.addCleanup(self.store.chmod, original_mode)

        denied = PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(path))
        self.assertEqual(
            (self._run("rm", "broken"), self._snapshot()),
            ((1, "", f"sessions: cannot delete session 'broken': {denied}\n"), before),
        )

    def test_send_by_id_rejects_nonfinite_session_json_and_preserves_queue(self):
        saved = self._saved()
        path = self.store / f"{saved.id}.json"
        envelope = saved.to_envelope()
        envelope["usage"] = {"total": float("nan")}
        path.write_text(json.dumps(envelope, allow_nan=True), encoding="utf-8")
        mailbox = self.store / saved.id / "mailbox"
        mailbox.parent.mkdir(mode=0o700)
        mailbox.mkdir(mode=0o700)
        (mailbox / "20260101T000000.000000-abcdef.msg").write_bytes(b"keep this queued")
        before = self._snapshot()
        diagnostic = (
            f"sessions: invalid session JSON in {path}: "
            "non-finite JSON number 'NaN' is not permitted\n"
        )

        result = self._run("send", saved.id, "do not queue this")

        with self.subTest(check="diagnostic"):
            self.assertEqual(result, (1, "", diagnostic))
        with self.subTest(check="store contents"):
            self.assertEqual(self._snapshot(), before)

    def test_send_by_id_reports_unreadable_session_without_creating_a_mailbox(self):
        saved = self._saved()
        path = self.store / f"{saved.id}.json"
        before = self._snapshot()
        original_mode = stat.S_IMODE(path.stat().st_mode)
        path.chmod(0)
        try:
            self.assertFalse(os.access(path, os.R_OK), "fixture must really deny reads")
            result = self._run("send", saved.id, "do not queue this")
        finally:
            path.chmod(original_mode)

        denied = PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(path))
        with self.subTest(check="diagnostic"):
            self.assertEqual(
                result, (1, "", f"sessions: cannot read session {path}: {denied}\n")
            )
        with self.subTest(check="store contents"):
            self.assertEqual(self._snapshot(), before)

    def test_unfinished_envelope_is_not_a_saved_session(self):
        saved = self._saved()
        envelope = self.store / f"{saved.id}.json"
        envelope.rename(envelope.with_suffix(".tmp"))
        before = self._snapshot()
        missing = f"sessions: no session named {saved.id!r}\n"

        for args, expected in (
            (
                ("show", saved.id),
                (1, "", f"sessions: no session {saved.id!r} in {self.store}\n"),
            ),
            (("send", saved.id, "hello"), (1, "", missing)),
            (("ls", "--json"), (0, "[]\n", "")),
            (("rm", saved.id), (1, "", missing)),
        ):
            with self.subTest(args=args):
                self.assertEqual(
                    (self._run(*args), self._snapshot()), (expected, before)
                )

    def test_empty_steer_preserves_inflight_mailbox_write_and_pending_count(self):
        saved = self._saved()
        mailbox = self.store / saved.id / "mailbox"
        mailbox.parent.mkdir(mode=0o700)
        mailbox.mkdir(mode=0o700)
        queued = mailbox / "20260101T000000.000000-abcdef.msg"
        inflight = mailbox / "20260101T000001.000000-abcdef.tmp"
        queued.write_bytes(b"already queued")
        inflight.write_bytes(b"unfinished message")
        before = self._snapshot()

        empty = (2, "", "sessions: empty steering message\n")
        for target in (saved.id, "latest"):
            with self.subTest(target=target):
                self.assertEqual(
                    (
                        self._run("send", target, "-", stdin=" \t\n"),
                        self._snapshot(),
                    ),
                    (empty, before),
                )

        listing = [
            {
                "id": saved.id,
                "command": "code",
                "updated": saved.updated,
                "messages": 1,
                "model": "fixture-model",
                "pending": 1,
            }
        ]
        code, out, err = self._run("ls", "--json")
        self.assertEqual(
            (code, json.loads(out), err, self._snapshot()), (0, listing, "", before)
        )

        # A rejected steer has not consumed a queue slot. The next valid
        # steer adds exactly one finished message, not the in-flight write.
        result = self._run("send", "latest", "-", stdin="\n retry this \n")
        after = self._snapshot()
        self.assertEqual(
            (result, {name: after.get(name) for name in before}),
            (
                (
                    0,
                    "",
                    f"queued steering message for session {saved.id} (2 pending)\n",
                ),
                before,
            ),
        )
        added = set(after) - set(before)
        self.assertEqual(
            sorted(
                (Path(name).parent, Path(name).suffix, after[name][1]) for name in added
            ),
            [(mailbox.relative_to(self.store), ".msg", b"retry this")],
        )
        listing[0]["pending"] = 2
        code, out, err = self._run("ls", "--json")
        self.assertEqual(
            (code, json.loads(out), err, self._snapshot()), (0, listing, "", after)
        )

    def test_send_unicode_whitespace_preserves_queued_steers(self):
        saved = self._saved()
        mailbox = self.store / saved.id / "mailbox"
        mailbox.mkdir(parents=True)
        (mailbox / "20260101T000000.000000-abcdef.msg").write_bytes(b"keep this queued")
        before = self._snapshot()
        whitespace = "\u00a0\u2003\u3000"

        for message, stdin in ((whitespace, ""), ("-", whitespace)):
            with self.subTest(use_stdin=message == "-"):
                self.assertEqual(
                    (
                        self._run("send", saved.id, message, stdin=stdin),
                        self._snapshot(),
                    ),
                    ((2, "", "sessions: empty steering message\n"), before),
                )

    def test_send_by_id_rejects_invalid_utf8_and_preserves_queue(self):
        saved = self._saved()
        path = self.store / f"{saved.id}.json"
        path.write_bytes(b"\xff")
        mailbox = self.store / saved.id / "mailbox"
        mailbox.mkdir(parents=True)
        (mailbox / "20260101T000000.000000-abcdef.msg").write_bytes(b"keep this queued")
        before = self._snapshot()
        diagnostic = (
            f"sessions: invalid session JSON in {path}: "
            "'utf-8' codec can't decode byte 0xff in position 0: invalid start byte\n"
        )

        result = self._run("send", saved.id, "do not queue this")

        with self.subTest(check="diagnostic"):
            self.assertEqual(result, (1, "", diagnostic))
        with self.subTest(check="store contents"):
            self.assertEqual(self._snapshot(), before)

    def test_missing_send_and_rm_ignore_a_caller_transcript_with_the_same_name(self):
        transcript = Path("absent")
        payload = b'[{"role":"user","content":"keep this transcript"}]'
        transcript.write_bytes(payload)

        for args in (("send", "absent", "hello"), ("rm", "absent")):
            with self.subTest(args=args):
                self.assertEqual(
                    (self._run(*args), self._snapshot(), transcript.read_bytes()),
                    ((1, "", "sessions: no session named 'absent'\n"), None, payload),
                )

    def test_corrupt_session_with_a_non_string_message_role(self):
        self.store.mkdir()
        path = self.store / "broken.json"
        path.write_text(
            json.dumps(
                {"command": "code", "messages": [{"role": ["user"], "content": "hi"}]}
            ),
            encoding="utf-8",
        )
        invalid_transcript = (
            1,
            "",
            "sessions: transcript must be a JSON list of message objects\n",
        )

        for args, expected in (
            (("show", "broken"), invalid_transcript),
            (("ls", "--json"), (0, "[]\n", "")),
            (("send", "latest", "hello"), (1, "", NO_CODE_SESSION)),
            (("send", "broken", "hello"), invalid_transcript),
        ):
            before = self._snapshot()
            with self.subTest(args=args, check="diagnostic"):
                self.assertEqual(self._run(*args), expected)
            with self.subTest(args=args, check="store contents"):
                self.assertEqual(self._snapshot(), before)

    def test_invalid_context_archive_is_reported_or_skipped_without_writes(self):
        saved = self._saved()
        path = self.store / f"{saved.id}.json"
        envelope = saved.to_envelope()
        envelope["context_archive"] = {"entries": []}
        path.write_text(json.dumps(envelope), encoding="utf-8")
        invalid_archive = (
            1,
            "",
            "sessions: invalid context archive: context_archive must be a JSON list\n",
        )

        for args, expected in (
            (("show", saved.id), invalid_archive),
            (("ls", "--json"), (0, "[]\n", "")),
            (("send", "latest", "do not queue this"), (1, "", NO_CODE_SESSION)),
            (("send", saved.id, "do not queue this"), invalid_archive),
        ):
            before = self._snapshot()
            with self.subTest(args=args):
                self.assertEqual(
                    (self._run(*args), self._snapshot()), (expected, before)
                )

    def test_missing_id_in_read_only_store_keeps_missing_diagnostics(self):
        self._saved()
        before = self._snapshot()
        original_mode = stat.S_IMODE(self.store.stat().st_mode)
        self.store.chmod(0o555)
        self.addCleanup(self.store.chmod, original_mode)

        for args, diagnostic in (
            (("show", "absent"), f"sessions: no session 'absent' in {self.store}\n"),
            (("send", "absent", "hello"), "sessions: no session named 'absent'\n"),
            (("rm", "absent"), "sessions: no session named 'absent'\n"),
        ):
            with self.subTest(args=args):
                self.assertEqual(
                    (self._run(*args), self._snapshot()), ((1, "", diagnostic), before)
                )

    def test_stdin_dash_is_one_character_and_whitespace_only_is_empty(self):
        saved = self._saved()
        mailbox = self.store / saved.id / "mailbox"

        result = self._run("send", saved.id, "-", stdin=" \t-\n")
        self.assertEqual(
            (result, [(path.suffix, path.read_bytes()) for path in mailbox.glob("*")]),
            (
                (
                    0,
                    "",
                    f"queued steering message for session {saved.id} (1 pending)\n",
                ),
                [(".msg", b"-")],
            ),
        )

        before = self._snapshot()
        self.assertEqual(
            (self._run("send", saved.id, "-", stdin=" \t\n"), self._snapshot()),
            ((2, "", "sessions: empty steering message\n"), before),
        )

    def test_send_checks_entire_stdin_before_rejecting_an_empty_message(self):
        saved = self._saved()
        mailbox = self.store / saved.id / "mailbox"
        empty = (2, "", "sessions: empty steering message\n")
        before = self._snapshot()

        # Multiple blank lines are empty; a blank first line alone is not enough
        # to classify an input stream as empty.
        self.assertEqual(
            (self._run("send", saved.id, "-", stdin="\n \t\n"), self._snapshot()),
            (empty, before),
        )
        result = self._run(
            "send", saved.id, "-", stdin="\n \t\nfirst line\nsecond line\n"
        )
        self.assertEqual(
            (result, [(p.suffix, p.read_bytes()) for p in mailbox.glob("*")]),
            (
                (
                    0,
                    "",
                    f"queued steering message for session {saved.id} (1 pending)\n",
                ),
                [(".msg", b"first line\nsecond line")],
            ),
        )
        before = self._snapshot()
        self.assertEqual(
            (self._run("send", "latest", "-", stdin="\n \t\n"), self._snapshot()),
            (empty, before),
        )

    def test_invalid_protected_system_message_count_rejects_session(self):
        saved = self._saved()
        envelope = saved.to_envelope()
        envelope["messages"].insert(0, {"role": "system", "content": "fixture"})
        path = self.store / f"{saved.id}.json"
        mailbox = self.store / saved.id / "mailbox"
        mailbox.mkdir(parents=True)
        (mailbox / "20260101T000000.000000-abcdef.msg").write_bytes(b"keep queued")
        invalid_count = (1, "", "sessions: protected_system_messages is invalid\n")

        # Exactly one leading system message makes True numerically in range.
        for count in (-1, 2, True):
            envelope["protected_system_messages"] = count
            path.write_text(json.dumps(envelope), encoding="utf-8")
            before = self._snapshot()
            for args, expected in (
                (("show", saved.id), invalid_count),
                (("ls", "--json"), (0, "[]\n", "")),
                (("send", "latest", "hello"), (1, "", NO_CODE_SESSION)),
                (("send", saved.id, "hello"), invalid_count),
            ):
                with self.subTest(count=count, args=args):
                    self.assertEqual(
                        (self._run(*args), self._snapshot()), (expected, before)
                    )

    def test_rm_retries_after_store_becomes_writable(self):
        self._saved(command="chat")
        after_removal = self._snapshot()
        saved = self._saved()
        mailbox = self.store / saved.id / "mailbox"
        mailbox.mkdir(parents=True)
        (mailbox / "20260101T000000.000000-abcdef.msg").write_bytes(b"keep until rm")
        before = self._snapshot()
        original_mode = stat.S_IMODE(self.store.stat().st_mode)
        self.store.chmod(0o555)
        try:
            path = self.store / f"{saved.id}.json"
            denied = PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(path))
            diagnostic = f"sessions: cannot delete session '{saved.id}': {denied}\n"
            self.assertEqual(
                (self._run("rm", saved.id), self._snapshot()),
                ((1, "", diagnostic), before),
            )
        finally:
            self.store.chmod(original_mode)

        self.assertEqual(
            (self._run("rm", saved.id), self._snapshot()),
            ((0, "", f"removed session '{saved.id}'.\n"), after_removal),
        )

    def test_empty_id_is_rejected_without_mutating_a_populated_store(self):
        self._saved()
        before = self._snapshot()

        for args in (("show", ""), ("send", "", "hello"), ("rm", "")):
            with self.subTest(args=args):
                self.assertEqual(
                    (self._run(*args), self._snapshot()),
                    ((1, "", "sessions: no session id given\n"), before),
                )

    def test_discovery_ignores_newer_unreadable_session(self):
        saved = self._saved()
        path = self.store / "000-unreadable.json"
        envelope = saved.to_envelope()
        envelope.update(id=path.stem, updated="9999-01-01T00:00:00+00:00")
        path.write_text(json.dumps(envelope), encoding="utf-8")
        before = self._snapshot()
        original_mode = stat.S_IMODE(path.stat().st_mode)
        path.chmod(0)
        try:
            self.assertFalse(os.access(path, os.R_OK), "fixture must really deny reads")
            listing = self._run("ls", "--json")
            result = self._run("send", "latest", "queue for the readable session")
        finally:
            path.chmod(original_mode)

        code, out, err = listing
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(
            json.loads(out),
            [
                {
                    "id": saved.id,
                    "command": "code",
                    "updated": saved.updated,
                    "messages": 1,
                    "model": "fixture-model",
                    "pending": 0,
                }
            ],
        )
        self.assertEqual(
            result,
            (0, "", f"queued steering message for session {saved.id} (1 pending)\n"),
        )
        mailbox = self.store / saved.id / "mailbox"
        self.assertEqual(
            [(entry.suffix, entry.read_bytes()) for entry in mailbox.iterdir()],
            [(".msg", b"queue for the readable session")],
        )
        self.assertEqual(
            {
                name: entry
                for name, entry in self._snapshot().items()
                if Path(name).parts[0] != saved.id
            },
            before,
        )

    def test_file_at_store_path_is_preserved_when_sessions_are_unavailable(self):
        payload = b"keep the file occupying the session store"
        self.store.write_bytes(payload)
        mode = stat.S_IMODE(self.store.stat().st_mode)
        path = self.store / "absent.json"
        blocked = NotADirectoryError(
            errno.ENOTDIR, os.strerror(errno.ENOTDIR), str(path)
        )

        for args, expected in (
            (("ls",), (0, "", EMPTY_STORE)),
            (("ls", "--json"), (0, "[]\n", "")),
            (
                ("show", "absent"),
                (1, "", f"sessions: no session 'absent' in {self.store}\n"),
            ),
            (
                ("send", "absent", "hello"),
                (1, "", "sessions: no session named 'absent'\n"),
            ),
            (("send", "latest", "hello"), (1, "", NO_CODE_SESSION)),
            (
                ("rm", "absent"),
                (1, "", f"sessions: cannot delete session 'absent': {blocked}\n"),
            ),
        ):
            with self.subTest(args=args):
                self.assertEqual(self._run(*args), expected)
                self.assertEqual(
                    (
                        self.store.is_file(),
                        self.store.read_bytes(),
                        stat.S_IMODE(self.store.stat().st_mode),
                    ),
                    (True, payload, mode),
                )

    def test_send_missing_target_is_reported_before_empty_message(self):
        self._saved(command="chat")
        before = self._snapshot()

        for target, diagnostic in (
            ("absent", "sessions: no session named 'absent'\n"),
            ("latest", NO_CODE_SESSION),
        ):
            for message, stdin in (("", ""), ("-", " \t\n")):
                with self.subTest(target=target, message=message):
                    self.assertEqual(
                        self._run("send", target, message, stdin=stdin),
                        (1, "", diagnostic),
                    )
                    self.assertEqual(self._snapshot(), before)

    def test_show_and_discovery_reject_non_list_message_containers(self):
        saved = self._saved()
        path = self.store / f"{saved.id}.json"
        envelope = saved.to_envelope()
        invalid = (
            1,
            "",
            "sessions: transcript must be a JSON list of message objects\n",
        )

        # An empty list is legitimate, but explicit non-list values are not
        # transcripts, even when their Python truth value is false.
        for messages in ({"role": "user"}, {}, "not a list", "", 0, False):
            envelope["messages"] = messages
            path.write_text(json.dumps(envelope), encoding="utf-8")
            before = self._snapshot()
            for args, expected in (
                (("show", saved.id), invalid),
                (("ls", "--json"), (0, "[]\n", "")),
            ):
                with self.subTest(messages=messages, args=args):
                    self.assertEqual(self._run(*args), expected)
                with self.subTest(messages=messages, args=args, check="store contents"):
                    self.assertEqual(self._snapshot(), before)

    def test_send_never_queues_for_sessions_with_non_list_message_containers(self):
        saved = self._saved()
        path = self.store / f"{saved.id}.json"
        envelope = saved.to_envelope()
        self._saved(command="chat")
        invalid = (
            1,
            "",
            "sessions: transcript must be a JSON list of message objects\n",
        )

        for messages in ({"role": "user"}, {}, "not a list", "", 0, False):
            envelope["messages"] = messages
            path.write_text(json.dumps(envelope), encoding="utf-8")
            for target, expected in (
                (saved.id, invalid),
                ("latest", (1, "", NO_CODE_SESSION)),
            ):
                before = self._snapshot()
                result = self._run("send", target, "do not queue this")
                with self.subTest(messages=messages, target=target, check="diagnostic"):
                    self.assertEqual(result, expected)
                with self.subTest(
                    messages=messages, target=target, check="store contents"
                ):
                    self.assertEqual(self._snapshot(), before)

    def test_empty_transcript_is_a_saved_session_not_an_empty_store(self):
        saved = self._saved()
        envelope = saved.to_envelope()
        envelope["messages"] = []
        path = self.store / f"{saved.id}.json"
        path.write_text(json.dumps(envelope), encoding="utf-8")
        before = self._snapshot()

        code, out, err = self._run("ls", "--json")
        self.assertEqual(
            (code, err, json.loads(out), self._snapshot()),
            (
                0,
                "",
                [
                    {
                        "id": saved.id,
                        "command": "code",
                        "updated": saved.updated,
                        "messages": 0,
                        "model": "fixture-model",
                        "pending": 0,
                    }
                ],
                before,
            ),
        )
        # Resolving latest must find the zero-message session. The error is
        # about the steering text, not the absence of a saved conversation.
        self.assertEqual(
            (self._run("send", "latest", ""), self._snapshot()),
            ((2, "", "sessions: empty steering message\n"), before),
        )
        self.assertEqual(
            (self._run("rm", saved.id), self._snapshot()),
            ((0, "", f"removed session '{saved.id}'.\n"), {}),
        )
        self.assertEqual(
            (self._run("ls", "--json"), self._snapshot()),
            ((0, "[]\n", ""), {}),
        )

    def test_empty_steer_on_read_only_store_preserves_existing_mailbox(self):
        saved = self._saved()
        mailbox = self.store / saved.id / "mailbox"
        mailbox.mkdir(parents=True)
        (mailbox / "20260101T000000.000000-abcdef.msg").write_bytes(b"keep queued")
        original_mode = stat.S_IMODE(self.store.stat().st_mode)
        self.store.chmod(0o555)
        self.addCleanup(self.store.chmod, original_mode)
        self.assertFalse(
            os.access(self.store, os.W_OK), "fixture must really deny writes"
        )
        before = self._snapshot()

        self.assertTrue(os.access(mailbox, os.W_OK), "mailbox must remain writable")

        # An existing mailbox is still writable even though the store root
        # is not. Rejection must not queue an empty message in either case.
        for target in (saved.id, "latest"):
            for message, stdin in (("", ""), ("-", " \t\n")):
                with self.subTest(target=target, message=message):
                    self.assertEqual(
                        (
                            self._run("send", target, message, stdin=stdin),
                            self._snapshot(),
                        ),
                        ((2, "", "sessions: empty steering message\n"), before),
                    )

    def test_empty_steer_preserves_read_only_mailbox_modes_and_contents(self):
        saved = self._saved()
        mailbox = self.store / saved.id / "mailbox"
        mailbox.mkdir(parents=True)
        (mailbox / "20260101T000000.000000-abcdef.msg").write_bytes(b"keep queued")
        for directory in (mailbox.parent, mailbox):
            self.addCleanup(directory.chmod, stat.S_IMODE(directory.stat().st_mode))
            directory.chmod(0o555)

        before = self._snapshot()
        # A rejected send must not chmod either directory to prepare a write.
        for target in (saved.id, "latest"):
            for text, stdin in (("", ""), ("-", " \t\n")):
                with self.subTest(target=target, text=text):
                    self.assertEqual(
                        (
                            self._run("send", target, text, stdin=stdin),
                            self._snapshot(),
                        ),
                        ((2, "", "sessions: empty steering message\n"), before),
                    )

    def test_rm_retries_unreadable_corrupt_session_after_directory_write_restored(self):
        self._saved(command="chat")
        retained = self._snapshot()
        path = self.store / "broken.json"
        path.write_bytes(b'{"messages":')
        mailbox = self.store / "broken" / "mailbox"
        mailbox.mkdir(parents=True)
        (mailbox / "20260101T000000.000000-abcdef.msg").write_bytes(
            b"keep until removal succeeds"
        )
        before = self._snapshot()
        file_mode = stat.S_IMODE(path.stat().st_mode)
        store_mode = stat.S_IMODE(self.store.stat().st_mode)
        denied = PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(path))

        # Both reading the damaged envelope and unlinking it are denied.
        # A failed removal must report the unlink error, not attempt to parse
        # the file or discard its still-accessible mailbox.
        path.chmod(0)
        self.store.chmod(0o555)
        try:
            self.assertFalse(os.access(path, os.R_OK))
            self.assertFalse(os.access(self.store, os.W_OK))
            with self.subTest(phase="blocked"):
                self.assertEqual(
                    (self._run("rm", "broken"), stat.S_IMODE(path.stat().st_mode)),
                    (
                        (
                            1,
                            "",
                            f"sessions: cannot delete session 'broken': {denied}\n",
                        ),
                        0,
                    ),
                )
        finally:
            self.store.chmod(store_mode)
            if path.exists():
                path.chmod(file_mode)
        self.assertEqual(self._snapshot(), before)

        # Restore directory access only for the retry: the envelope must
        # still be unreadable. Removing it does not require reading its JSON.
        path.chmod(0)
        try:
            self.assertFalse(os.access(path, os.R_OK))
            self.assertTrue(os.access(self.store, os.W_OK))
            with self.subTest(phase="retry"):
                self.assertEqual(
                    self._run("rm", "broken"),
                    (0, "", "removed session 'broken'.\n"),
                )
        finally:
            if path.exists():
                path.chmod(file_mode)
        self.assertEqual(self._snapshot(), retained)
        self.assertEqual(
            (self._run("rm", "broken"), self._snapshot()),
            ((1, "", "sessions: no session named 'broken'\n"), retained),
        )

    def test_rm_unreadable_corrupt_envelope_in_writable_store(self):
        self._saved(command="chat")
        expected = self._snapshot()
        path = self.store / "broken.json"
        path.write_bytes(b'{"unfinished":')
        original_mode = stat.S_IMODE(path.stat().st_mode)
        path.chmod(0)
        try:
            self.assertFalse(os.access(path, os.R_OK))
            self.assertFalse(os.access(path, os.W_OK))
            self.assertTrue(os.access(self.store, os.W_OK))
            # Unlinking an envelope needs permission on the containing directory,
            # not permission to read or write the malformed file itself.
            result = self._run("rm", "broken")
        finally:
            if path.exists():
                path.chmod(original_mode)

        self.assertEqual(
            (result, self._snapshot()),
            ((0, "", "removed session 'broken'.\n"), expected),
        )

    def test_empty_steer_rejected_before_blocked_mailbox_creation(self):
        saved = self._saved()
        mailbox = self.store / saved.id / "mailbox"
        mailbox.parent.mkdir()
        mailbox.write_bytes(b"retain the file occupying the mailbox path")
        before = self._snapshot()

        for target in (saved.id, "latest"):
            for message, stdin in (("", ""), ("-", " \t\n")):
                with self.subTest(target=target, message=message):
                    self.assertEqual(
                        (
                            self._run("send", target, message, stdin=stdin),
                            self._snapshot(),
                        ),
                        ((2, "", "sessions: empty steering message\n"), before),
                    )

    def test_send_latest_read_only_store_does_not_create_mailbox(self):
        saved = self._saved()
        before = self._snapshot()
        original_mode = stat.S_IMODE(self.store.stat().st_mode)
        self.store.chmod(0o555)
        self.addCleanup(self.store.chmod, original_mode)
        self.assertFalse(os.access(self.store, os.W_OK))
        denied = PermissionError(
            errno.EACCES, os.strerror(errno.EACCES), str(self.store / saved.id)
        )

        self.assertEqual(
            (self._run("send", "latest", "valid steering message"), self._snapshot()),
            ((1, "", f"sessions: could not queue message: {denied}\n"), before),
        )

    def test_explicit_empty_steer_does_not_fall_back_to_nonempty_stdin(self):
        saved = self._saved()
        mailbox = self.store / saved.id / "mailbox"
        mailbox.mkdir(parents=True)
        (mailbox / "20260101T000000.000000-abcdef.msg").write_bytes(b"keep queued")
        before = self._snapshot()

        # Only the literal dash opts in to reading stdin. Even available input
        # must not turn an explicitly empty argument into a queued message.
        for target in (saved.id, "latest"):
            for message in ("", " \t\n"):
                with self.subTest(target=target, message=message):
                    self.assertEqual(
                        (
                            self._run("send", target, message, stdin="not requested\n"),
                            self._snapshot(),
                        ),
                        ((2, "", "sessions: empty steering message\n"), before),
                    )

    def test_missing_id_with_saved_prefix_does_not_select_the_saved_session(self):
        saved = self._saved()
        mailbox = self.store / saved.id / "mailbox"
        mailbox.mkdir(parents=True)
        (mailbox / "20260101T000000.000000-abcdef.msg").write_bytes(b"keep queued")
        before = self._snapshot()
        # A unique partial id is still not a saved session's exact id.
        missing = saved.id[:-1]
        for args, diagnostic in (
            (("show", missing), f"sessions: no session {missing!r} in {self.store}\n"),
            (("send", missing, "hello"), f"sessions: no session named {missing!r}\n"),
            (("rm", missing), f"sessions: no session named {missing!r}\n"),
        ):
            with self.subTest(args=args):
                self.assertEqual(
                    (self._run(*args), self._snapshot()), ((1, "", diagnostic), before)
                )

    def test_case_mismatched_id_is_missing_not_the_saved_session(self):
        # A case typo must not resolve to another conversation when the
        # backing filesystem distinguishes the two names.
        saved = sessions.new_session(
            "code",
            messages=[{"role": "user", "content": "retain this conversation"}],
        )
        saved.id = "20260101T000000-abcdef"
        sessions.save(saved)
        mailbox = self.store / saved.id / "mailbox"
        mailbox.mkdir(parents=True)
        (mailbox / "20260101T000001.000000-abcdef.msg").write_bytes(b"keep queued")
        before = self._snapshot()

        # The exact spelling still resolves; here only the empty message is
        # invalid. The empty steer must leave the queued message unchanged.
        self.assertEqual(
            (self._run("send", saved.id, ""), self._snapshot()),
            ((2, "", "sessions: empty steering message\n"), before),
        )

        missing = "20260101T000000-ABCDEF"
        for args, diagnostic in (
            (("show", missing), f"sessions: no session {missing!r} in {self.store}\n"),
            (("send", missing, "hello"), f"sessions: no session named {missing!r}\n"),
            (("send", missing, ""), f"sessions: no session named {missing!r}\n"),
            (("rm", missing), f"sessions: no session named {missing!r}\n"),
        ):
            with self.subTest(args=args):
                self.assertEqual(
                    (self._run(*args), self._snapshot()), ((1, "", diagnostic), before)
                )

    def test_missing_id_with_surrounding_whitespace_is_not_trimmed(self):
        saved = self._saved()
        mailbox = self.store / saved.id / "mailbox"
        mailbox.mkdir(parents=True)
        (mailbox / "20260101T000000.000000-abcdef.msg").write_bytes(b"keep queued")
        before = self._snapshot()

        # A typo in the id is not the same as whitespace in a steering message.
        # Stripping the id could send to or remove the wrong saved conversation.
        for missing in (" " + saved.id, saved.id + " ", "\t" + saved.id):
            for args, diagnostic in (
                (
                    ("show", missing),
                    f"sessions: no session {missing!r} in {self.store}\n",
                ),
                (
                    ("send", missing, "hello"),
                    f"sessions: no session named {missing!r}\n",
                ),
                (("rm", missing), f"sessions: no session named {missing!r}\n"),
            ):
                with self.subTest(args=args):
                    self.assertEqual(
                        (self._run(*args), self._snapshot()),
                        ((1, "", diagnostic), before),
                    )
        self.assertEqual(
            (self._run("send", saved.id, " "), self._snapshot()),
            ((2, "", "sessions: empty steering message\n"), before),
        )

    def test_concatenated_session_documents_are_not_a_valid_steering_target(self):
        saved = self._saved()
        self._saved(command="chat")
        path = self.store / f"{saved.id}.json"
        # A complete envelope followed by another JSON document is still corrupt.
        # A reader that accepts only the first document would silently steer it.
        envelope = json.dumps(saved.to_envelope())
        path.write_text(envelope + "\n{}\n", encoding="utf-8")
        before = self._snapshot()
        diagnostic = (
            f"sessions: invalid session JSON in {path}: "
            f"Extra data: line 2 column 1 (char {len(envelope) + 1})\n"
        )
        invalid = (1, "", diagnostic)

        for args, expected in (
            (("show", saved.id), invalid),
            (("send", "latest", "hello"), (1, "", NO_CODE_SESSION)),
            (("send", saved.id, "hello"), invalid),
        ):
            with self.subTest(args=args, check="diagnostic"):
                self.assertEqual(self._run(*args), expected)
            with self.subTest(args=args, check="store contents"):
                self.assertEqual(self._snapshot(), before)

    def test_send_preserves_file_occupying_session_sidecar_path(self):
        saved = self._saved()
        sidecar = self.store / saved.id
        sidecar.write_bytes(b"keep the file occupying the session sidecar")
        before = self._snapshot()
        blocked = NotADirectoryError(
            errno.ENOTDIR, os.strerror(errno.ENOTDIR), str(sidecar / "mailbox")
        )
        expected = (1, "", f"sessions: could not queue message: {blocked}\n")

        for target in (saved.id, "latest"):
            with self.subTest(target=target):
                self.assertEqual(
                    (self._run("send", target, "hello"), self._snapshot()),
                    (expected, before),
                )

    def test_orphaned_mailbox_does_not_count_as_a_saved_session(self):
        mailbox = self.store / "orphan" / "mailbox"
        mailbox.mkdir(parents=True)
        (mailbox / "20260101T000000.000000-abcdef.msg").write_bytes(b"keep queued")
        before = self._snapshot()

        for args, expected in (
            (("ls",), (0, "", EMPTY_STORE)),
            (("ls", "--json"), (0, "[]\n", "")),
            (("send", "latest", "hello"), (1, "", NO_CODE_SESSION)),
        ):
            with self.subTest(args=args):
                self.assertEqual(
                    (self._run(*args), self._snapshot()), (expected, before)
                )

    def test_rm_reports_read_only_orphan_mailbox_and_can_retry(self):
        self._saved(command="chat")
        after_removal = self._snapshot()
        mailbox = self.store / "orphan" / "mailbox"
        mailbox.mkdir(parents=True)
        message = mailbox / "20260101T000000.000000-abcdef.msg"
        message.write_bytes(b"keep queued until removal succeeds")
        original_mode = stat.S_IMODE(mailbox.stat().st_mode)
        mailbox.chmod(0o555)
        try:
            self.assertFalse(os.access(mailbox, os.W_OK))
            self.assertTrue(os.access(self.store, os.W_OK))
            before = self._snapshot()
            # rmtree cannot unlink a child of a read-only directory even
            # when the store root itself is writable.
            denied = PermissionError(
                errno.EACCES, os.strerror(errno.EACCES), message.name
            )
            diagnostic = f"sessions: cannot delete session 'orphan': {denied}\n"
            result = self._run("rm", "orphan")
            with self.subTest(check="diagnostic"):
                self.assertEqual(result, (1, "", diagnostic))
            with self.subTest(check="store contents"):
                self.assertEqual(self._snapshot(), before)
        finally:
            mailbox.chmod(original_mode)

        self.assertEqual(
            (self._run("rm", "orphan"), self._snapshot()),
            ((0, "", "removed session 'orphan'.\n"), after_removal),
        )

    def test_partially_corrupt_transcript_is_rejected_even_with_valid_messages(self):
        saved = self._saved()
        path = self.store / f"{saved.id}.json"
        envelope = saved.to_envelope()
        valid = {"role": "user", "content": "valid message"}
        malformed = {"content": "missing role"}
        invalid = (
            1,
            "",
            "sessions: transcript must be a JSON list of message objects\n",
        )

        # Neither checking just the first message nor checking just the last
        # message is sufficient: every entry must be a valid message object.
        for messages in ([valid, malformed], [malformed, valid]):
            envelope["messages"] = messages
            path.write_text(json.dumps(envelope), encoding="utf-8")
            before = self._snapshot()
            for args, expected in (
                (("show", saved.id), invalid),
                (("ls",), (0, "", EMPTY_STORE)),
                (("ls", "--json"), (0, "[]\n", "")),
                (("send", "latest", "do not queue this"), (1, "", NO_CODE_SESSION)),
            ):
                with self.subTest(messages=messages, args=args, check="diagnostic"):
                    self.assertEqual(self._run(*args), expected)
                with self.subTest(messages=messages, args=args, check="store contents"):
                    self.assertEqual(self._snapshot(), before)

    def test_corrupt_transcript_with_non_object_members_is_not_steerable(self):
        saved = self._saved()
        path = self.store / f"{saved.id}.json"
        envelope = saved.to_envelope()
        valid_message = envelope["messages"][0]
        mailbox = self.store / saved.id / "mailbox"
        mailbox.mkdir(parents=True)
        (mailbox / "20260101T000000.000000-abcdef.msg").write_bytes(b"keep queued")
        invalid = (
            1,
            "",
            "sessions: transcript must be a JSON list of message objects\n",
        )

        # A valid first message must not hide a corrupt later entry. Strings
        # and arrays containing "role" are not message objects either.
        for member in (None, 7, "role", ["role"]):
            envelope["messages"] = [valid_message, member]
            path.write_text(json.dumps(envelope), encoding="utf-8")
            before = self._snapshot()
            for args, expected in (
                (("show", saved.id), invalid),
                (("ls", "--json"), (0, "[]\n", "")),
                (("send", "latest", "hello"), (1, "", NO_CODE_SESSION)),
                (("send", saved.id, "hello"), invalid),
            ):
                with self.subTest(member=member, args=args, check="diagnostic"):
                    self.assertEqual(self._run(*args), expected)
                with self.subTest(member=member, args=args, check="store contents"):
                    self.assertEqual(self._snapshot(), before)

    def test_corrupt_recency_metadata_is_not_a_discoverable_session(self):
        saved = self._saved()
        path = self.store / f"{saved.id}.json"
        envelope = saved.to_envelope()
        # The stored updated timestamp is an ISO-8601 string. A non-string
        # value must not make an otherwise well-formed envelope steerable.
        for updated in (123, ["2026-01-01T00:00:00+00:00"]):
            envelope["updated"] = updated
            path.write_text(json.dumps(envelope), encoding="utf-8")
            before = self._snapshot()
            for args, expected in (
                (("ls",), (0, "", EMPTY_STORE)),
                (("ls", "--json"), (0, "[]\n", "")),
                (("send", "latest", ""), (1, "", NO_CODE_SESSION)),
            ):
                with self.subTest(updated=updated, args=args):
                    self.assertEqual(
                        (self._run(*args), self._snapshot()), (expected, before)
                    )

    def test_corrupt_recency_metadata_does_not_hide_valid_code_session(self):
        saved = self._saved()
        envelope = saved.to_envelope()
        envelope.update(id="broken", updated=123)
        (self.store / "broken.json").write_text(json.dumps(envelope), encoding="utf-8")
        before = self._snapshot()
        expected_listing = [
            {
                "id": saved.id,
                "command": "code",
                "updated": saved.updated,
                "messages": 1,
                "model": "fixture-model",
                "pending": 0,
            }
        ]
        # Discovery must skip the corrupt timestamp rather than attempting to
        # compare it with the legitimate ISO timestamp while sorting sessions.
        with self.subTest(action="ls"):
            code, out, err = self._run("ls", "--json")
            self.assertEqual((code, json.loads(out), err), (0, expected_listing, ""))
            self.assertEqual(self._snapshot(), before)
        with self.subTest(action="send"):
            self.assertEqual(
                (self._run("send", "latest", ""), self._snapshot()),
                ((2, "", "sessions: empty steering message\n"), before),
            )

    def test_corrupt_transcript_after_valid_turn_is_not_a_saved_session(self):
        saved = self._saved(command="chat")
        broken = self._saved()
        path = self.store / f"{broken.id}.json"
        envelope = broken.to_envelope()
        mailbox = self.store / broken.id / "mailbox"
        mailbox.parent.mkdir(mode=0o700)
        mailbox.mkdir(mode=0o700)
        (mailbox / "20260101T000000.000000-abcdef.msg").write_bytes(b"keep queued")
        invalid = (
            1,
            "",
            "sessions: transcript must be a JSON list of message objects\n",
        )
        valid_listing = [
            {
                "id": saved.id,
                "command": saved.command,
                "updated": saved.updated,
                "messages": 1,
                "model": saved.model,
                "pending": 0,
            }
        ]

        # A valid first message must not hide malformed later turns. Keep the
        # unrelated saved chat and the corrupt code session's existing queue.
        for bad_turn in (None, [], 42, {"content": "missing role"}):
            envelope["messages"] = broken.messages + [bad_turn]
            path.write_text(json.dumps(envelope), encoding="utf-8")
            before = self._snapshot()
            for args, expected in (
                (("show", broken.id), invalid),
                (("send", "latest", "hello"), (1, "", NO_CODE_SESSION)),
            ):
                with self.subTest(bad_turn=bad_turn, args=args, check="diagnostic"):
                    self.assertEqual(self._run(*args), expected)
                with self.subTest(bad_turn=bad_turn, args=args, check="store contents"):
                    self.assertEqual(self._snapshot(), before)

            with self.subTest(bad_turn=bad_turn, args=("ls", "--json")):
                code, out, err = self._run("ls", "--json")
                self.assertEqual(
                    (code, err, json.loads(out), self._snapshot()),
                    (0, "", valid_listing, before),
                )

            # Check the explicit send last so an erroneous write cannot cause
            # later read-only checks to fail for the wrong reason.
            with self.subTest(bad_turn=bad_turn, args=("send", broken.id, "hello")):
                before_send = self._snapshot()
                result = self._run("send", broken.id, "hello")
                with self.subTest(check="diagnostic"):
                    self.assertEqual(result, invalid)
                with self.subTest(check="store contents"):
                    self.assertEqual(self._snapshot(), before_send)

    def test_malformed_json_numbers_do_not_resolve_as_saved_sessions(self):
        self.store.mkdir()
        path = self.store / "broken.json"
        valid = (
            '{"venice_session":3,"command":"code","messages":[],"usage":{"total":1e+2}}'
        )
        # A leading zero in the version or a truncated exponent in usage
        # makes the whole document invalid, not just the numeric field.
        for payload, detail in (
            (
                valid.replace('"venice_session":3', '"venice_session":03'),
                "Expecting ',' delimiter: line 1 column 20 (char 19)",
            ),
            (
                valid.replace("1e+2", "1e+"),
                "Expecting ',' delimiter: line 1 column 70 (char 69)",
            ),
        ):
            path.write_text(payload, encoding="utf-8")
            before = self._snapshot()
            invalid = (1, "", f"sessions: invalid session JSON in {path}: {detail}\n")
            for args, expected in (
                (("show", "broken"), invalid),
                (("ls",), (0, "", EMPTY_STORE)),
                (("ls", "--json"), (0, "[]\n", "")),
                (("send", "latest", ""), (1, "", NO_CODE_SESSION)),
                (("send", "broken", ""), invalid),
            ):
                with self.subTest(payload=payload, args=args):
                    self.assertEqual(
                        (self._run(*args), self._snapshot()), (expected, before)
                    )

        # The corrected exponent is legal JSON. Empty input must now be
        # rejected because of its content rather than the target's validity.
        path.write_text(valid, encoding="utf-8")
        repaired = self._snapshot()
        for target in ("broken", "latest"):
            with self.subTest(target=target, phase="repaired"):
                self.assertEqual(
                    (self._run("send", target, ""), self._snapshot()),
                    ((2, "", "sessions: empty steering message\n"), repaired),
                )

    def test_nonfinite_json_constants_are_rejected_by_inspection_and_discovery(self):
        self.store.mkdir()
        path = self.store / "broken.json"
        for constant in ("NaN", "Infinity", "-Infinity"):
            payload = (
                '{"command":"code","messages":[],"usage":{"total":' + constant + "}}\n"
            )
            path.write_text(payload, encoding="utf-8")
            before = self._snapshot()
            diagnostic = (
                f"sessions: invalid session JSON in {path}: "
                f"non-finite JSON number {constant!r} is not permitted\n"
            )
            for args, expected in (
                (("show", "broken"), (1, "", diagnostic)),
                (("ls",), (0, "", EMPTY_STORE)),
                (("ls", "--json"), (0, "[]\n", "")),
                (("send", "latest", "hello"), (1, "", NO_CODE_SESSION)),
            ):
                with self.subTest(constant=constant, args=args):
                    self.assertEqual(
                        (self._run(*args), self._snapshot()), (expected, before)
                    )

    def test_send_rejects_infinite_usage_without_appending_to_existing_queue(self):
        for constant in ("Infinity", "-Infinity"):
            saved = self._saved()
            path = self.store / f"{saved.id}.json"
            envelope = saved.to_envelope()
            envelope["usage"] = {"total": float(constant)}
            path.write_text(json.dumps(envelope, allow_nan=True), encoding="utf-8")
            mailbox = self.store / saved.id / "mailbox"
            mailbox.parent.mkdir(mode=0o700)
            mailbox.mkdir(mode=0o700)
            queued = mailbox / "20260101T000000.000000-abcdef.msg"
            queued.write_bytes(b"keep queued")
            queued.chmod(0o600)
            before = self._snapshot()
            diagnostic = (
                f"sessions: invalid session JSON in {path}: "
                f"non-finite JSON number {constant!r} is not permitted\n"
            )
            with self.subTest(constant=constant, check="diagnostic"):
                self.assertEqual(
                    self._run("send", saved.id, "do not queue this"),
                    (1, "", diagnostic),
                )
            with self.subTest(constant=constant, check="store contents"):
                self.assertEqual(self._snapshot(), before)

    def test_uncommitted_session_save_is_not_a_saved_session(self):
        # A complete envelope can exist under .tmp just before atomic rename.
        # It must not become visible or steerable until the save commits.
        self.store.mkdir()
        saved = sessions.new_session("code", messages=[])
        temporary = self.store / f"{saved.id}.tmp"
        temporary.write_text(json.dumps(saved.to_envelope()), encoding="utf-8")
        before = self._snapshot()

        for args, expected in (
            (("ls",), (0, "", EMPTY_STORE)),
            (("ls", "--json"), (0, "[]\n", "")),
            (
                ("show", saved.id),
                (1, "", f"sessions: no session '{saved.id}' in {self.store}\n"),
            ),
            (
                ("send", saved.id, "hello"),
                (1, "", f"sessions: no session named '{saved.id}'\n"),
            ),
            (("send", "latest", "hello"), (1, "", NO_CODE_SESSION)),
            (
                ("rm", saved.id),
                (1, "", f"sessions: no session named '{saved.id}'\n"),
            ),
        ):
            with self.subTest(args=args, check="diagnostic"):
                self.assertEqual(self._run(*args), expected)
            with self.subTest(args=args, check="store contents"):
                self.assertEqual(self._snapshot(), before)

    def test_corrupt_committed_save_does_not_fall_back_to_temporary_envelope(self):
        saved = self._saved()
        committed = self.store / f"{saved.id}.json"
        temporary = committed.with_suffix(".tmp")
        temporary.write_bytes(committed.read_bytes())
        committed.write_bytes(b"{")
        before = self._snapshot()
        diagnostic = (
            f"sessions: invalid session JSON in {committed}: "
            "Expecting property name enclosed in double quotes: line 1 column 2 (char 1)\n"
        )

        for args, expected in (
            (("show", saved.id), (1, "", diagnostic)),
            (("ls", "--json"), (0, "[]\n", "")),
            (("send", "latest", "hello"), (1, "", NO_CODE_SESSION)),
            (("send", saved.id, "hello"), (1, "", diagnostic)),
        ):
            with self.subTest(args=args, check="diagnostic"):
                self.assertEqual(self._run(*args), expected)
            with self.subTest(args=args, check="store contents"):
                self.assertEqual(self._snapshot(), before)

        # Removing the corrupt committed envelope must not promote or remove
        # the separate temporary file, and the session must remain absent.
        after = {temporary.name: before[temporary.name]}
        self.assertEqual(
            (self._run("rm", saved.id), self._snapshot()),
            ((0, "", f"removed session '{saved.id}'.\n"), after),
        )
        self.assertEqual(
            (self._run("send", "latest", "hello"), self._snapshot()),
            ((1, "", NO_CODE_SESSION), after),
        )

    def test_latest_rejects_store_with_chat_and_corrupt_code_and_pending_steers(self):
        chat = self._saved(command="chat")
        broken = self._saved(command="code")
        envelope = broken.to_envelope()
        envelope["messages"] = [{"content": "missing role"}]
        (self.store / f"{broken.id}.json").write_text(
            json.dumps(envelope), encoding="utf-8"
        )
        for saved in (chat, broken):
            mailbox = self.store / saved.id / "mailbox"
            mailbox.mkdir(parents=True)
            (mailbox / "20260101T000000.000000-abcdef.msg").write_bytes(
                f"retain queue for {saved.command}".encode()
            )
        before = self._snapshot()

        # A nonempty listing and pre-existing mailboxes do not establish
        # that a valid code session exists. Never fall back to the chat.
        plain = (
            f"{chat.id}  [chat]  {chat.updated}  1 msgs  fixture-model  (1 pending)\n"
        )
        with self.subTest(action="ls"):
            self.assertEqual(
                (self._run("ls"), self._snapshot()), ((0, plain, ""), before)
            )
        with self.subTest(action="ls --json"):
            code, out, err = self._run("ls", "--json")
            self.assertEqual(
                (code, json.loads(out), err, self._snapshot()),
                (
                    0,
                    [
                        {
                            "id": chat.id,
                            "command": "chat",
                            "updated": chat.updated,
                            "messages": 1,
                            "model": "fixture-model",
                            "pending": 1,
                        }
                    ],
                    "",
                    before,
                ),
            )
        with self.subTest(action="send latest"):
            self.assertEqual(
                (self._run("send", "latest", "hello"), self._snapshot()),
                ((1, "", NO_CODE_SESSION), before),
            )

    def test_read_only_empty_store_keeps_missing_diagnostics_and_mode(self):
        self.store.mkdir()
        self.addCleanup(self.store.chmod, stat.S_IMODE(self.store.stat().st_mode))
        self.store.chmod(0o555)
        self.assertFalse(os.access(self.store, os.W_OK), "fixture must deny writes")

        for args, expected in (
            (("ls",), (0, "", EMPTY_STORE)),
            (("ls", "--json"), (0, "[]\n", "")),
            (
                ("show", "absent"),
                (1, "", f"sessions: no session 'absent' in {self.store}\n"),
            ),
            (
                ("send", "absent", "hello"),
                (1, "", "sessions: no session named 'absent'\n"),
            ),
            (("send", "latest", "hello"), (1, "", NO_CODE_SESSION)),
            (("rm", "absent"), (1, "", "sessions: no session named 'absent'\n")),
        ):
            with self.subTest(args=args):
                self.assertEqual(
                    (
                        self._run(*args),
                        self._snapshot(),
                        stat.S_IMODE(self.store.stat().st_mode),
                    ),
                    (expected, {}, 0o555),
                )

    def test_bom_prefixed_envelope_is_rejected_without_changing_existing_queue(self):
        saved = self._saved()
        path = self.store / f"{saved.id}.json"
        # A text editor may prepend a UTF-8 BOM to an otherwise valid save.
        # The strict JSON reader must not accept the file for steering when
        # inspection and discovery classify it as invalid.
        path.write_bytes(b"\xef\xbb\xbf" + path.read_bytes())
        mailbox = self.store / saved.id / "mailbox"
        mailbox.parent.mkdir(mode=0o700)
        mailbox.mkdir(mode=0o700)
        queued = mailbox / "20260101T000000.000000-abcdef.msg"
        queued.write_bytes(b"keep queued")
        queued.chmod(0o600)
        before = self._snapshot()
        invalid = (
            1,
            "",
            (
                f"sessions: invalid session JSON in {path}: "
                "Unexpected UTF-8 BOM (decode using utf-8-sig): "
                "line 1 column 1 (char 0)\n"
            ),
        )

        for args, expected in (
            (("show", saved.id), invalid),
            (("ls",), (0, "", EMPTY_STORE)),
            (("ls", "--json"), (0, "[]\n", "")),
            (("send", "latest", "hello"), (1, "", NO_CODE_SESSION)),
            (("send", saved.id, "hello"), invalid),
        ):
            with self.subTest(args=args, check="diagnostic"):
                self.assertEqual(self._run(*args), expected)
            with self.subTest(args=args, check="store contents"):
                self.assertEqual(self._snapshot(), before)

    def test_rm_reports_read_only_archive_of_saved_session_and_can_retry(self):
        other = self._saved(command="chat")
        unrelated = self._snapshot()
        saved = self._saved()
        archive = self.store / saved.id / "context_archive"
        archive.mkdir(parents=True)
        blob = archive / "retained.json"
        payload = b'[{"role":"user","content":"retain this archive"}]'
        blob.write_bytes(payload)
        original_mode = stat.S_IMODE(archive.stat().st_mode)
        archive.chmod(0o555)
        try:
            self.assertFalse(os.access(archive, os.W_OK))
            self.assertTrue(os.access(self.store, os.W_OK))
            denied = PermissionError(errno.EACCES, os.strerror(errno.EACCES), blob.name)
            # Removing an envelope does not count as removing the session
            # while its archive survives. Report the I/O failure, and leave
            # the blocked file and the unrelated session intact for retry.
            with self.subTest(check="diagnostic"):
                self.assertEqual(
                    self._run("rm", saved.id),
                    (
                        1,
                        "",
                        f"sessions: cannot delete session '{saved.id}': {denied}\n",
                    ),
                )
            with self.subTest(check="blocked archive"):
                self.assertEqual(blob.read_bytes(), payload)
                self.assertEqual(stat.S_IMODE(archive.stat().st_mode), 0o555)
            with self.subTest(check="unrelated session"):
                name = f"{other.id}.json"
                self.assertEqual(self._snapshot()[name], unrelated[name])
        finally:
            archive.chmod(original_mode)

        self.assertEqual(
            (self._run("rm", saved.id), self._snapshot()),
            ((0, "", f"removed session '{saved.id}'.\n"), unrelated),
        )

    def _saved_with_archive(self):
        saved = self._saved()
        archive = ContextArchive()
        archive.bind(sessions.context_archive_dir(saved.id))
        archive.commit(
            archive.stage(
                [
                    {"role": "user", "content": "first archived turn"},
                    {"role": "assistant", "content": "second archived turn"},
                ]
            )
        )
        saved.context_archive = archive.to_envelope()
        sessions.save(saved)
        return saved

    def test_corrupt_second_archive_entry_rejects_inspection_and_steering(self):
        saved = self._saved_with_archive()
        path = self.store / f"{saved.id}.json"
        mailbox = self.store / saved.id / "mailbox"
        mailbox.mkdir()
        (mailbox / "20260101T000000.000000-abcdef.msg").write_bytes(b"keep queued")

        # A valid archive prefix and valid live transcript cannot make an
        # envelope with a malformed later archive entry safe to resume.
        for field, value in (("bytes", -1), ("chars", True)):
            envelope = json.loads(json.dumps(saved.to_envelope()))
            envelope["context_archive"][1][field] = value
            path.write_text(json.dumps(envelope), encoding="utf-8")
            before = self._snapshot()
            invalid = (
                1,
                "",
                f"sessions: invalid context archive: context_archive entry ctx-000002 has invalid {field}\n",
            )
            for args, expected in (
                (("show", saved.id), invalid),
                (("ls",), (0, "", EMPTY_STORE)),
                (("ls", "--json"), (0, "[]\n", "")),
                (("send", "latest", "hello"), (1, "", NO_CODE_SESSION)),
                (("send", saved.id, "hello"), invalid),
            ):
                with self.subTest(field=field, args=args, check="diagnostic"):
                    self.assertEqual(self._run(*args), expected)
                with self.subTest(field=field, args=args, check="store contents"):
                    self.assertEqual(self._snapshot(), before)

    def test_rm_corrupt_archive_session_preserves_unrelated_archive(self):
        self._saved_with_archive()
        before = self._snapshot()
        broken = self._saved_with_archive()
        path = self.store / f"{broken.id}.json"
        envelope = broken.to_envelope()
        envelope["context_archive"][1]["bytes"] = -1
        path.write_text(json.dumps(envelope), encoding="utf-8")

        # Removal is not a resume: corrupt metadata must not prevent deleting
        # the requested envelope and all its archived data.
        self.assertEqual(
            (self._run("rm", broken.id), self._snapshot()),
            ((0, "", f"removed session {broken.id!r}.\n"), before),
        )
        self.assertEqual(
            (self._run("rm", broken.id), self._snapshot()),
            ((1, "", f"sessions: no session named {broken.id!r}\n"), before),
        )

    def test_search_only_store_distinguishes_discovery_from_direct_lookup_and_rm(
        self,
    ):
        saved = self._saved()
        mailbox = self.store / saved.id / "mailbox"
        mailbox.mkdir(parents=True)
        (mailbox / "20260101T000000.000000-abcdef.msg").write_bytes(b"keep queued")
        before = self._snapshot()
        original_mode = stat.S_IMODE(self.store.stat().st_mode)
        path = self.store / f"{saved.id}.json"
        denied = PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(path))
        shown = (
            f"id:      {saved.id}\n"
            "command: code\n"
            f"created: {saved.created}\n"
            f"updated: {saved.updated}\n"
            "model:   fixture-model\n"
            "messages: 1\n"
            "  by role: user=1\n"
            "pending steers: 1\n"
        )

        # Search permission allows direct access to known files, but neither
        # directory enumeration nor deletion of its entries.
        for args, expected in (
            (("ls",), (0, "", EMPTY_STORE)),
            (("ls", "--json"), (0, "[]\n", "")),
            (("send", "latest", "hello"), (1, "", NO_CODE_SESSION)),
            (("show", saved.id), (0, shown, "")),
            (
                ("rm", saved.id),
                (1, "", f"sessions: cannot delete session {saved.id!r}: {denied}\n"),
            ),
        ):
            with self.subTest(args=args):
                self.store.chmod(0o100)
                try:
                    self.assertTrue(os.access(self.store, os.X_OK))
                    self.assertFalse(os.access(self.store, os.R_OK))
                    self.assertFalse(os.access(self.store, os.W_OK))
                    with self.subTest(check="diagnostic"):
                        self.assertEqual(self._run(*args), expected)
                    with self.subTest(check="store mode"):
                        self.assertEqual(stat.S_IMODE(self.store.stat().st_mode), 0o100)
                finally:
                    self.store.chmod(original_mode)
                with self.subTest(check="store contents"):
                    self.assertEqual(self._snapshot(), before)

    def test_rm_retry_without_directory_read_permission(self):
        self._saved(command="chat")
        unrelated = self._snapshot()
        saved = self._saved()
        mailbox = self.store / saved.id / "mailbox"
        mailbox.mkdir(parents=True)
        (mailbox / "20260101T000000.000000-abcdef.msg").write_bytes(b"keep until rm")
        before = self._snapshot()
        path = self.store / f"{saved.id}.json"
        denied = PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(path))
        original_mode = stat.S_IMODE(self.store.stat().st_mode)

        # A search-only directory allows access by known name but not deletion.
        self.store.chmod(0o100)
        try:
            self.assertEqual(
                tuple(
                    os.access(self.store, flag) for flag in (os.R_OK, os.W_OK, os.X_OK)
                ),
                (False, False, True),
            )
            self.assertEqual(
                (self._run("rm", saved.id), stat.S_IMODE(self.store.stat().st_mode)),
                (
                    (
                        1,
                        "",
                        f"sessions: cannot delete session {saved.id!r}: {denied}\n",
                    ),
                    0o100,
                ),
            )
        finally:
            self.store.chmod(original_mode)
        self.assertEqual(self._snapshot(), before)

        # Grant only write permission: discovery still cannot enumerate the
        # store, but known IDs support direct lookup and removal. Empty input
        # must not initialize or modify a mailbox to compensate for that.
        self.store.chmod(0o300)
        try:
            self.assertEqual(
                tuple(
                    os.access(self.store, flag) for flag in (os.R_OK, os.W_OK, os.X_OK)
                ),
                (False, True, True),
            )
            for args, expected in (
                (("ls",), (0, "", EMPTY_STORE)),
                (("ls", "--json"), (0, "[]\n", "")),
                (("send", "latest", ""), (1, "", NO_CODE_SESSION)),
                (("send", saved.id, ""), (2, "", "sessions: empty steering message\n")),
                (("rm", "absent"), (1, "", "sessions: no session named 'absent'\n")),
            ):
                with self.subTest(args=args):
                    self.assertEqual(
                        (self._run(*args), stat.S_IMODE(self.store.stat().st_mode)),
                        (expected, 0o300),
                    )
                    # Inspect through the known paths, without granting read
                    # permission to the store or changing the next command's fixture.
                    self.assertEqual(path.read_bytes(), before[path.name][1])
                    self.assertEqual(
                        sorted(p.read_bytes() for p in mailbox.iterdir()),
                        [b"keep until rm"],
                    )
            self.assertEqual(
                (self._run("rm", saved.id), stat.S_IMODE(self.store.stat().st_mode)),
                ((0, "", f"removed session '{saved.id}'.\n"), 0o300),
            )
            self.assertEqual(
                self._run("rm", saved.id),
                (1, "", f"sessions: no session named {saved.id!r}\n"),
            )
        finally:
            self.store.chmod(original_mode)
        self.assertEqual(self._snapshot(), unrelated)

    def test_empty_steer_distinguishes_corrupt_session_from_repaired_session(self):
        saved = self._saved()
        path = self.store / f"{saved.id}.json"
        original = path.read_bytes()
        mailbox = self.store / saved.id / "mailbox"
        mailbox.mkdir(parents=True)
        (mailbox / "20260101T000000.000000-abcdef.msg").write_bytes(b"keep queued")
        valid_snapshot = self._snapshot()
        path.write_bytes(b"{")
        corrupt_snapshot = self._snapshot()
        corrupt_error = (
            f"sessions: invalid session JSON in {path}: "
            "Expecting property name enclosed in double quotes: line 1 column 2 (char 1)\n"
        )

        # A corrupt target is unavailable, even when the requested message is
        # empty. Repairing just the envelope should restore target resolution
        # without consuming or appending to the existing mailbox.
        for state, snapshot, named_error, latest_error in (
            (
                "corrupt",
                corrupt_snapshot,
                (1, "", corrupt_error),
                (1, "", NO_CODE_SESSION),
            ),
            (
                "repaired",
                valid_snapshot,
                (2, "", "sessions: empty steering message\n"),
                (2, "", "sessions: empty steering message\n"),
            ),
        ):
            if state == "repaired":
                path.write_bytes(original)
            for target, expected in ((saved.id, named_error), ("latest", latest_error)):
                for message, stdin in (("", ""), ("-", " \t\n")):
                    with self.subTest(state=state, target=target, message=message):
                        self.assertEqual(
                            self._run("send", target, message, stdin=stdin), expected
                        )
                    with self.subTest(
                        state=state, target=target, message=message, check="store"
                    ):
                        self.assertEqual(self._snapshot(), snapshot)

    def test_unescaped_newline_in_saved_message_is_rejected_without_queueing(self):
        self.store.mkdir()
        path = self.store / "broken.json"
        # A hand-edited transcript may contain a literal newline inside a JSON
        # string rather than an escaped newline. The surrounding JSON is intact.
        path.write_bytes(
            b'{"command":"code","messages":[{"role":"user","content":"first\nsecond"}]}'
        )
        mailbox = self.store / "broken" / "mailbox"
        mailbox.mkdir(parents=True)
        (mailbox / "20260101T000000.000000-abcdef.msg").write_bytes(b"keep queued")
        before = self._snapshot()
        diagnostic = (
            f"sessions: invalid session JSON in {path}: "
            "Invalid control character at: line 1 column 62 (char 61)\n"
        )

        # Direct steering must reject the same malformed document as show,
        # even though the session file and a preexisting mailbox both exist.
        for args, expected in (
            (("show", "broken"), (1, "", diagnostic)),
            (("ls", "--json"), (0, "[]\n", "")),
            (("send", "latest", "hello"), (1, "", NO_CODE_SESSION)),
            (("send", "broken", "hello"), (1, "", diagnostic)),
        ):
            with self.subTest(args=args):
                self.assertEqual(
                    (self._run(*args), self._snapshot()), (expected, before)
                )

    def test_malformed_unicode_escape_is_not_a_saved_session(self):
        self.store.mkdir()
        path = self.store / "broken.json"
        # A hand-edited Unicode escape is invalid JSON, even when all the
        # envelope delimiters are intact and the file is valid UTF-8.
        payload = (
            r'{"command":"code","messages":[{"role":"user","content":"caf\u00Z9"}]}'
        )
        path.write_bytes(payload.encode("utf-8"))
        before = self._snapshot()
        diagnostic = (
            f"sessions: invalid session JSON in {path}: "
            "Invalid \\uXXXX escape: line 1 column 61 (char 60)\n"
        )
        for args, expected in (
            (("show", "broken"), (1, "", diagnostic)),
            (("ls",), (0, "", EMPTY_STORE)),
            (("ls", "--json"), (0, "[]\n", "")),
            (("send", "latest", "hello"), (1, "", NO_CODE_SESSION)),
            (("send", "broken", ""), (1, "", diagnostic)),
        ):
            with self.subTest(args=args):
                self.assertEqual(
                    (self._run(*args), self._snapshot()), (expected, before)
                )

        # Fixing just the escape makes the same envelope a usable target.
        # An empty steer must then be rejected as such, not as a missing id.
        path.write_bytes(payload.replace(r"\u00Z9", r"\u00e9").encode("utf-8"))
        repaired = self._snapshot()
        for target in ("broken", "latest"):
            with self.subTest(target=target):
                self.assertEqual(
                    (self._run("send", target, ""), self._snapshot()),
                    ((2, "", "sessions: empty steering message\n"), repaired),
                )
        self.assertEqual(
            (self._run("rm", "broken"), self._snapshot()),
            ((0, "", "removed session 'broken'.\n"), {}),
        )

    def test_list_cat_and_remove_aliases_on_empty_store(self):
        self.store.mkdir()
        before = self._snapshot()
        for args, expected in (
            (("list",), (0, "", EMPTY_STORE)),
            (("list", "--json"), (0, "[]\n", "")),
            (
                ("cat", "absent"),
                (1, "", f"sessions: no session 'absent' in {self.store}\n"),
            ),
            (("remove", "absent"), (1, "", "sessions: no session named 'absent'\n")),
        ):
            with self.subTest(args=args):
                self.assertEqual(
                    (self._run(*args), self._snapshot()), (expected, before)
                )

    def test_cat_and_remove_aliases_handle_corruption_in_read_only_store(self):
        self.store.mkdir()
        path = self.store / "broken.json"
        path.write_bytes(b" \t\n")
        before = self._snapshot()
        original_mode = stat.S_IMODE(self.store.stat().st_mode)
        self.store.chmod(0o555)
        try:
            self.assertFalse(os.access(self.store, os.W_OK))
            denied = PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(path))
            diagnostic = (
                f"sessions: invalid session JSON in {path}: "
                "Expecting value: line 2 column 1 (char 3)\n"
            )
            for args, expected in (
                (("cat", "broken"), (1, "", diagnostic)),
                (("list", "--json"), (0, "[]\n", "")),
                (
                    ("remove", "broken"),
                    (1, "", f"sessions: cannot delete session 'broken': {denied}\n"),
                ),
            ):
                with self.subTest(args=args):
                    self.assertEqual(
                        (self._run(*args), self._snapshot()), (expected, before)
                    )
        finally:
            self.store.chmod(original_mode)

        # Once the store is writable, the same alias must remove the corrupt
        # file without parsing it, and a repeated removal must report absence.
        for expected in (
            (0, "", "removed session 'broken'.\n"),
            (1, "", "sessions: no session named 'broken'\n"),
        ):
            with self.subTest(expected=expected):
                self.assertEqual(
                    (self._run("remove", "broken"), self._snapshot()), (expected, {})
                )

    def test_trailing_comma_after_unicode_message_rejects_corrupt_session(self):
        self.store.mkdir()
        path = self.store / "broken.json"
        # A trailing comma is invalid even when every preceding message is
        # complete. Non-ASCII text makes the decoder's character position
        # distinct from the byte offset in the saved UTF-8 document.
        payload = (
            '{"command":"code","messages":[\n  {"role":"user","content":"café"},\n]}\n'
        )
        path.write_text(payload, encoding="utf-8")
        mailbox = self.store / "broken" / "mailbox"
        mailbox.mkdir(parents=True)
        mailbox.parent.chmod(0o700)
        mailbox.chmod(0o700)
        (mailbox / "20260101T000000.000000-abcdef.msg").write_bytes(b"retain queued")
        before = self._snapshot()
        diagnostic = (
            f"sessions: invalid session JSON in {path}: "
            f"Expecting value: line 3 column 1 (char {payload.index(']')})\n"
        )
        for args, expected in (
            (("show", "broken"), (1, "", diagnostic)),
            (("ls",), (0, "", EMPTY_STORE)),
            (("ls", "--json"), (0, "[]\n", "")),
            (("send", "latest", "hello"), (1, "", NO_CODE_SESSION)),
            (("send", "broken", "hello"), (1, "", diagnostic)),
        ):
            with self.subTest(args=args, check="diagnostic"):
                self.assertEqual(self._run(*args), expected)
            with self.subTest(args=args, check="store"):
                self.assertEqual(self._snapshot(), before)

    def test_missing_required_arguments_do_not_modify_populated_store(self):
        saved = self._saved()
        before = self._snapshot()
        # Omitting a positional argument is a parser error, unlike passing
        # an empty string. In particular, stdin cannot supply an omitted
        # message: the caller must explicitly pass "-" to read stdin.
        for args, missing in (
            (("show",), "id"),
            (("rm",), "id"),
            (("send",), "target, message"),
            (("send", saved.id), "message"),
            (("send", "latest"), "message"),
        ):
            out, err = io.StringIO(), io.StringIO()
            with self.subTest(args=args):
                with (
                    contextlib.redirect_stdout(out),
                    contextlib.redirect_stderr(err),
                    mock.patch.object(sys, "stdin", io.StringIO("not requested\n")),
                    self.assertRaises(SystemExit) as raised,
                ):
                    cli.main(["sessions", *args])
                self.assertEqual(raised.exception.code, 2)
                self.assertEqual(out.getvalue(), "")
                self.assertEqual(
                    err.getvalue().splitlines()[-1],
                    f"venice sessions {args[0]}: error: "
                    f"the following arguments are required: {missing}",
                )
                self.assertEqual(self._snapshot(), before)

    def test_latest_send_does_not_fall_back_after_write_failure_and_can_retry(self):
        older = self._saved()
        newest = self._saved()
        # Fix recency independently of wall-clock resolution or filesystem order.
        for session, stamp in (
            (older, "2026-01-01T00:00:00+00:00"),
            (newest, "2026-01-02T00:00:00+00:00"),
        ):
            envelope = session.to_envelope()
            envelope["updated"] = stamp
            (self.store / f"{session.id}.json").write_text(
                json.dumps(envelope), encoding="utf-8"
            )
        older_mailbox = self.store / older.id / "mailbox"
        older_mailbox.mkdir(parents=True, mode=0o700)
        (older_mailbox / "20260101T000000.000000-abcdef.msg").write_bytes(
            b"keep earlier steer"
        )
        before = self._snapshot()
        original_mode = stat.S_IMODE(self.store.stat().st_mode)
        denied = PermissionError(
            errno.EACCES, os.strerror(errno.EACCES), str(self.store / newest.id)
        )
        self.store.chmod(0o555)
        try:
            self.assertEqual(
                (os.access(self.store, os.W_OK), os.access(older_mailbox, os.W_OK)),
                (False, True),
            )
            # A write failure for the newest code session is not a reason to
            # steer an older session whose existing mailbox is still writable.
            self.assertEqual(
                (self._run("send", "latest", "failed attempt"), self._snapshot()),
                ((1, "", f"sessions: could not queue message: {denied}\n"), before),
            )
        finally:
            self.store.chmod(original_mode)

        result = self._run("send", "latest", "retry only")
        mailbox = self.store / newest.id / "mailbox"
        messages = [(path.suffix, path.read_bytes()) for path in mailbox.glob("*")]
        remaining = {
            name: entry
            for name, entry in self._snapshot().items()
            if Path(name).parts[0] != newest.id
        }
        # Only the retried message may appear, and no earlier queue or session
        # envelope may have been lost or changed during either attempt.
        self.assertEqual(
            (result, messages, remaining),
            (
                (
                    0,
                    "",
                    f"queued steering message for session {newest.id} (1 pending)\n",
                ),
                [(".msg", b"retry only")],
                before,
            ),
        )

    def _run_with_unconsumed_stdin(self, *args):
        source = io.StringIO("already read\nkeep this input\nnext line\n")
        source.readline()
        out, err = io.StringIO(), io.StringIO()
        with (
            contextlib.redirect_stdout(out),
            contextlib.redirect_stderr(err),
            mock.patch.object(sys, "stdin", source),
        ):
            code = cli.main(["sessions", *args])
        return (code, out.getvalue(), err.getvalue()), source.read()

    def test_missing_send_target_does_not_consume_stdin(self):
        # Resolve an unavailable target before reading a piped message. A
        # reader that is still waiting for input must not delay this error.
        for state in ("absent store", "chat-only store"):
            if state == "chat-only store":
                self._saved(command="chat")
            before = self._snapshot()
            for target, diagnostic in (
                ("absent", "sessions: no session named 'absent'\n"),
                ("latest", NO_CODE_SESSION),
            ):
                with self.subTest(state=state, target=target):
                    self.assertEqual(
                        (
                            self._run_with_unconsumed_stdin("send", target, "-"),
                            self._snapshot(),
                        ),
                        (((1, "", diagnostic), "keep this input\nnext line\n"), before),
                    )

    def test_explicit_empty_send_preserves_unread_stdin_and_existing_queue(self):
        saved = self._saved()
        mailbox = self.store / saved.id / "mailbox"
        mailbox.mkdir(parents=True)
        (mailbox / "20260101T000000.000000-abcdef.msg").write_bytes(b"keep queued")
        before = self._snapshot()
        # Only '-' requests stdin. Even if a caller supplies both an argument
        # and piped input, whitespace arguments must neither consume the input
        # nor append a message to the existing queue.
        for target in (saved.id, "latest"):
            for text in ("", " \t\n"):
                with self.subTest(target=target, text=text):
                    self.assertEqual(
                        (
                            self._run_with_unconsumed_stdin("send", target, text),
                            self._snapshot(),
                        ),
                        (
                            (
                                (2, "", "sessions: empty steering message\n"),
                                "keep this input\nnext line\n",
                            ),
                            before,
                        ),
                    )

    def test_renamed_session_rejects_stale_id_even_if_envelope_retains_it(self):
        saved = self._saved()
        old_path = self.store / f"{saved.id}.json"
        renamed_id = "renamed-session"
        new_path = self.store / f"{renamed_id}.json"
        # A restored backup can retain its original embedded id. The saved
        # filename, not that stale metadata, determines its store identity.
        old_path.rename(new_path)
        mailbox = self.store / renamed_id / "mailbox"
        mailbox.mkdir(parents=True, mode=0o700)
        mailbox.parent.chmod(0o700)
        queued = mailbox / "20260101T000000.000000-abcdef.msg"
        queued.write_bytes(b"keep queued")
        queued.chmod(0o600)
        before = self._snapshot()

        for args, expected in (
            (
                ("show", saved.id),
                (1, "", f"sessions: no session '{saved.id}' in {self.store}\n"),
            ),
            (
                ("send", saved.id, "do not queue"),
                (1, "", f"sessions: no session named '{saved.id}'\n"),
            ),
            (
                ("rm", saved.id),
                (1, "", f"sessions: no session named '{saved.id}'\n"),
            ),
            (("send", "latest", ""), (2, "", "sessions: empty steering message\n")),
        ):
            with self.subTest(args=args):
                self.assertEqual(
                    (self._run(*args), self._snapshot()), (expected, before)
                )

        code, out, err = self._run("ls", "--json")
        self.assertEqual(
            (code, json.loads(out), err, self._snapshot()),
            (
                0,
                [
                    {
                        "id": renamed_id,
                        "command": "code",
                        "updated": saved.updated,
                        "messages": 1,
                        "model": "fixture-model",
                        "pending": 1,
                    }
                ],
                "",
                before,
            ),
        )
        result = self._run("send", "latest", "retry")
        after = self._snapshot()
        additions = [
            (Path(name).parent, Path(name).suffix, entry)
            for name, entry in after.items()
            if name not in before
        ]
        self.assertEqual(
            (result, {name: after.get(name) for name in before}, additions),
            (
                (
                    0,
                    "",
                    f"queued steering message for session {renamed_id} (2 pending)\n",
                ),
                before,
                [(mailbox.relative_to(self.store), ".msg", (0o600, b"retry"))],
            ),
        )

    def test_show_imported_transcript_errors_preserve_saved_store(self):
        saved = self._saved()
        mailbox = self.store / saved.id / "mailbox"
        mailbox.mkdir(parents=True)
        (mailbox / "20260101T000000.000000-abcdef.msg").write_bytes(b"keep queued")
        before = self._snapshot()
        source = Path("exported.json")

        # A missing explicit transcript filename is not a missing store id.
        with self.subTest(state="missing"):
            self.assertEqual(
                (self._run("show", str(source)), source.exists(), self._snapshot()),
                (
                    (
                        1,
                        "",
                        "sessions: cannot read transcript exported.json: no such file\n",
                    ),
                    False,
                    before,
                ),
            )

        malformed = "sessions: transcript must be a JSON list of message objects\n"
        cases = (
            (
                b"{",
                (
                    "sessions: invalid session JSON in exported.json: "
                    "Expecting property name enclosed in double quotes: line 1 column 2 (char 1)\n"
                ),
            ),
            (b'[{"content":"missing role"}]', malformed),
            (b'{"unrelated":[]}', malformed),
        )
        for payload, diagnostic in cases:
            source.write_bytes(payload)
            with self.subTest(payload=payload):
                self.assertEqual(
                    (
                        self._run("show", str(source)),
                        source.read_bytes(),
                        self._snapshot(),
                    ),
                    ((1, "", diagnostic), payload, before),
                )

    def test_read_only_store_allows_existing_mailbox_send_but_not_session_removal(self):
        saved = self._saved()
        mailbox = self.store / saved.id / "mailbox"
        mailbox.mkdir(parents=True)
        mailbox.parent.chmod(0o700)
        mailbox.chmod(0o700)
        queued = mailbox / "20260101T000000.000000-abcdef.msg"
        queued.write_bytes(b"keep earlier steer")
        queued.chmod(0o600)
        before = self._snapshot()
        original_mode = stat.S_IMODE(self.store.stat().st_mode)
        self.store.chmod(0o555)
        self.addCleanup(self.store.chmod, original_mode)
        self.assertEqual(
            (os.access(self.store, os.W_OK), os.access(mailbox, os.W_OK)),
            (False, True),
        )

        # Only creation/removal of entries in the store root is blocked.
        # A pre-existing writable mailbox can still accept a valid steer.
        result = self._run("send", "latest", "next turn")
        after = self._snapshot()
        additions = [
            (Path(name).parent, Path(name).suffix, entry)
            for name, entry in after.items()
            if name not in before
        ]
        self.assertEqual(
            (result, {name: after.get(name) for name in before}, additions),
            (
                (
                    0,
                    "",
                    f"queued steering message for session {saved.id} (2 pending)\n",
                ),
                before,
                [(mailbox.relative_to(self.store), ".msg", (0o600, b"next turn"))],
            ),
        )

        # The failed rm must preserve both messages, even though it has
        # enough filesystem permission to delete files in the mailbox.
        path = self.store / f"{saved.id}.json"
        denied = PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(path))
        for args, expected in (
            (("send", saved.id, "-"), (2, "", "sessions: empty steering message\n")),
            (
                ("rm", saved.id),
                (1, "", f"sessions: cannot delete session {saved.id!r}: {denied}\n"),
            ),
        ):
            with self.subTest(args=args):
                self.assertEqual(
                    (
                        self._run(*args, stdin=" \n\t"),
                        self._snapshot(),
                        stat.S_IMODE(self.store.stat().st_mode),
                    ),
                    (expected, after, 0o555),
                )

        code, out, err = self._run("ls", "--json")
        self.assertEqual(
            (code, json.loads(out), err, self._snapshot()),
            (
                0,
                [
                    {
                        "id": saved.id,
                        "command": "code",
                        "updated": saved.updated,
                        "messages": 1,
                        "model": "fixture-model",
                        "pending": 2,
                    }
                ],
                "",
                after,
            ),
        )

    def test_empty_steer_does_not_confuse_unicode_text_with_whitespace(self):
        saved = self._saved()
        mailbox = self.store / saved.id / "mailbox"

        # One non-ASCII character is enough to make the input nonempty.
        # Trim surrounding whitespace but do not discard significant text.
        self.assertEqual(
            (
                self._run("send", saved.id, "-", stdin="\u00a0\t\u00e9\u3000\n"),
                [(p.suffix, p.read_bytes()) for p in mailbox.glob("*")],
            ),
            (
                (
                    0,
                    "",
                    f"queued steering message for session {saved.id} (1 pending)\n",
                ),
                [(".msg", "\u00e9".encode("utf-8"))],
            ),
        )
        before = self._snapshot()
        self.assertEqual(
            (
                self._run("send", "latest", "\u00a0\t\u3000\n"),
                self._snapshot(),
            ),
            ((2, "", "sessions: empty steering message\n"), before),
        )

    def test_rm_read_only_files_in_writable_store(self):
        self._saved(command="chat")
        remaining = self._snapshot()
        saved = self._saved()
        envelope = self.store / f"{saved.id}.json"
        mailbox = self.store / saved.id / "mailbox"
        mailbox.mkdir(parents=True)
        queued = mailbox / "20260101T000000.000000-abcdef.msg"
        queued.write_bytes(b"remove with session")
        envelope.chmod(0o400)
        queued.chmod(0o400)

        # Unlink requires write permission on the parent directories,
        # not on the envelope or mailbox message itself.
        self.assertEqual(
            (
                os.access(envelope, os.W_OK),
                os.access(queued, os.W_OK),
                os.access(self.store, os.W_OK),
                os.access(mailbox, os.W_OK),
            ),
            (False, False, True, True),
        )
        self.assertEqual(
            (self._run("rm", saved.id), self._snapshot()),
            ((0, "", f"removed session {saved.id!r}.\n"), remaining),
        )
        self.assertEqual(
            (self._run("rm", saved.id), self._snapshot()),
            ((1, "", f"sessions: no session named {saved.id!r}\n"), remaining),
        )

    def test_nested_backup_is_not_a_session_in_an_otherwise_empty_store(self):
        saved = self._saved()
        backups = self.store / "backups"
        backups.mkdir()
        filename = f"{saved.id}.json"
        (self.store / filename).rename(backups / filename)
        before = self._snapshot()

        # A valid envelope in a nested backup directory is not a committed
        # session at the store root. No command should discover or alter it.
        for args, expected in (
            (("ls",), (0, "", EMPTY_STORE)),
            (("ls", "--json"), (0, "[]\n", "")),
            (
                ("show", saved.id),
                (1, "", f"sessions: no session '{saved.id}' in {self.store}\n"),
            ),
            (
                ("send", saved.id, "hello"),
                (1, "", f"sessions: no session named '{saved.id}'\n"),
            ),
            (("send", "latest", "hello"), (1, "", NO_CODE_SESSION)),
            (
                ("rm", saved.id),
                (1, "", f"sessions: no session named '{saved.id}'\n"),
            ),
        ):
            with self.subTest(args=args):
                self.assertEqual(
                    (self._run(*args), self._snapshot()), (expected, before)
                )

    def test_discovery_recovers_when_store_search_permission_is_restored(self):
        saved = self._saved()
        mailbox = self.store / saved.id / "mailbox"
        mailbox.mkdir(parents=True)
        (mailbox / "20260101T000000.000000-abcdef.msg").write_bytes(b"keep queued")
        before = self._snapshot()
        original_mode = stat.S_IMODE(self.store.stat().st_mode)

        # Read permission alone lets directory enumeration see the filename,
        # but does not let discovery read the envelope inside the directory.
        for args, expected in (
            (("ls",), (0, "", EMPTY_STORE)),
            (("ls", "--json"), (0, "[]\n", "")),
            (("send", "latest", "hello"), (1, "", NO_CODE_SESSION)),
            (("send", "latest", ""), (1, "", NO_CODE_SESSION)),
        ):
            with self.subTest(args=args):
                self.store.chmod(0o600)
                try:
                    self.assertEqual(
                        (
                            os.access(self.store, os.R_OK),
                            os.access(self.store, os.X_OK),
                        ),
                        (True, False),
                    )
                    self.assertEqual(
                        (self._run(*args), stat.S_IMODE(self.store.stat().st_mode)),
                        (expected, 0o600),
                    )
                finally:
                    self.store.chmod(original_mode)
                self.assertEqual(self._snapshot(), before)

        # The same committed envelope and queued message are discoverable again
        # after restoring search permission. An empty steer now fails for its
        # text, rather than for the absence of an accessible code session.
        code, out, err = self._run("ls", "--json")
        self.assertEqual(
            (code, json.loads(out), err, self._snapshot()),
            (
                0,
                [
                    {
                        "id": saved.id,
                        "command": "code",
                        "updated": saved.updated,
                        "messages": 1,
                        "model": "fixture-model",
                        "pending": 1,
                    }
                ],
                "",
                before,
            ),
        )
        self.assertEqual(
            (self._run("send", "latest", ""), self._snapshot()),
            ((2, "", "sessions: empty steering message\n"), before),
        )

    def test_rm_cannot_unlink_from_writable_store_without_search_permission(self):
        self._saved(command="chat")
        remaining = self._snapshot()
        saved = self._saved()
        mailbox = self.store / saved.id / "mailbox"
        mailbox.mkdir(parents=True)
        (mailbox / "20260101T000000.000000-abcdef.msg").write_bytes(b"keep until rm")
        before = self._snapshot()
        original_mode = stat.S_IMODE(self.store.stat().st_mode)
        path = self.store / f"{saved.id}.json"
        denied = PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(path))

        # Unlink requires both write and search permission on the directory.
        self.store.chmod(0o600)
        try:
            self.assertEqual(
                (os.access(self.store, os.W_OK), os.access(self.store, os.X_OK)),
                (True, False),
            )
            self.assertEqual(
                (self._run("rm", saved.id), stat.S_IMODE(self.store.stat().st_mode)),
                (
                    (
                        1,
                        "",
                        f"sessions: cannot delete session {saved.id!r}: {denied}\n",
                    ),
                    0o600,
                ),
            )
        finally:
            self.store.chmod(original_mode)
        self.assertEqual(self._snapshot(), before)

        # The failed attempt must not remove the envelope or its mailbox.
        # Retrying after restoring permissions removes only the selected session.
        self.assertEqual(
            (self._run("rm", saved.id), self._snapshot()),
            ((0, "", f"removed session '{saved.id}'.\n"), remaining),
        )

    def test_send_can_retry_after_mailbox_path_collision_is_repaired(self):
        other = self._saved(command="chat")
        saved = self._saved()
        mailbox = self.store / saved.id / "mailbox"
        mailbox.parent.mkdir(mode=0o700)
        payload = b"keep this unrelated file"
        mailbox.write_bytes(payload)
        blocked = self._snapshot()
        collision = FileExistsError(
            errno.EEXIST, os.strerror(errno.EEXIST), str(mailbox)
        )

        # A failed write is not a queued message. Even with a valid target,
        # neither a collision nor an empty retry may change the store.
        self.assertEqual(
            (self._run("send", "latest", "failed message"), self._snapshot()),
            ((1, "", f"sessions: could not queue message: {collision}\n"), blocked),
        )
        self.assertEqual(
            (self._run("send", "latest", "-", stdin=" \t\n"), self._snapshot()),
            ((2, "", "sessions: empty steering message\n"), blocked),
        )
        backup = mailbox.with_name("mailbox.backup")
        mailbox.rename(backup)
        repaired = self._snapshot()

        # Once the operator moves the blocking file aside, an empty message
        # must still not create the mailbox. A valid retry queues only its own
        # text, not the failed request, and leaves the backup untouched.
        self.assertEqual(
            (self._run("send", saved.id, ""), self._snapshot()),
            ((2, "", "sessions: empty steering message\n"), repaired),
        )
        result = self._run("send", "latest", "-", stdin="  retry message\n")
        messages = [(path.suffix, path.read_bytes()) for path in mailbox.iterdir()]
        mailbox_prefix = f"{saved.id}/mailbox"
        remaining = {
            name: entry
            for name, entry in self._snapshot().items()
            if name != mailbox_prefix and not name.startswith(mailbox_prefix + "/")
        }
        self.assertEqual(
            (result, messages, remaining),
            (
                (
                    0,
                    "",
                    f"queued steering message for session {saved.id} (1 pending)\n",
                ),
                [(".msg", b"retry message")],
                repaired,
            ),
        )
        code, out, err = self._run("ls", "--json")
        pending = {row["id"]: row["pending"] for row in json.loads(out)}
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(pending, {saved.id: 1, other.id: 0})

    def test_cli_process_distinguishes_empty_stdin_from_missing_target(self):
        saved = self._saved()
        before = self._snapshot()
        # Exercise the module entry point with real OS pipes rather than
        # StringIO. This also checks the exit status seen by shell scripts.
        env = dict(os.environ, PYTHONPATH=str(Path(cli.__file__).resolve().parents[1]))
        command = [sys.executable, "-B", "-m", "venice", "sessions", "send"]
        empty = (2, "", "sessions: empty steering message\n")
        cases = (
            (saved.id, "-", {"stdin": subprocess.DEVNULL}, empty),
            ("latest", "-", {"input": ""}, empty),
            (saved.id, "-", {"input": " \r\n\t"}, empty),
            (saved.id, "", {"input": "must not be queued"}, empty),
            (
                "absent",
                "-",
                {"stdin": subprocess.DEVNULL},
                (1, "", "sessions: no session named 'absent'\n"),
            ),
        )
        for target, message, stdin, expected in cases:
            with self.subTest(target=target, message=message, stdin=stdin):
                result = subprocess.run(
                    [*command, target, message],
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=10,
                    check=False,
                    **stdin,
                )
                self.assertEqual(
                    (result.returncode, result.stdout, result.stderr, self._snapshot()),
                    (*expected, before),
                )

    def _run_sessions_process(self, *args):
        # Use the same isolated HOME/store/fake server as the in-process tests,
        # but observe the exit status and both streams from a fresh interpreter.
        env = dict(os.environ, PYTHONPATH=str(Path(cli.__file__).resolve().parents[1]))
        result = subprocess.run(
            [sys.executable, "-B", "-m", "venice", "sessions", *args],
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        return result.returncode, result.stdout, result.stderr

    def test_cli_process_empty_store_and_missing_ids(self):
        for args, expected in (
            (("ls",), (0, "", EMPTY_STORE)),
            (("ls", "--json"), (0, "[]\n", "")),
            (
                ("show", "absent"),
                (1, "", f"sessions: no session 'absent' in {self.store}\n"),
            ),
            (("rm", "absent"), (1, "", "sessions: no session named 'absent'\n")),
            (("send", "latest", "hello"), (1, "", NO_CODE_SESSION)),
        ):
            with self.subTest(args=args):
                self.assertEqual(
                    (self._run_sessions_process(*args), self._snapshot()),
                    (expected, None),
                )

    def test_cli_process_corrupt_session_reports_error_without_traceback(self):
        self.store.mkdir()
        path = self.store / "broken.json"
        path.write_bytes(b"\xff")
        before = self._snapshot()
        diagnostic = (
            f"sessions: invalid session JSON in {path}: "
            "'utf-8' codec can't decode byte 0xff in position 0: invalid start byte\n"
        )
        for args, expected in (
            (("show", "broken"), (1, "", diagnostic)),
            (("ls", "--json"), (0, "[]\n", "")),
            (("send", "latest", "please continue"), (1, "", NO_CODE_SESSION)),
            (("send", "broken", "please continue"), (1, "", diagnostic)),
        ):
            with self.subTest(args=args):
                self.assertEqual(
                    (self._run_sessions_process(*args), self._snapshot()),
                    (expected, before),
                )

    def test_cli_process_rm_corrupt_session_then_reports_missing_id(self):
        self._saved()
        remaining = self._snapshot()
        (self.store / "broken.json").write_bytes(b'{"messages":')
        for expected in (
            (0, "", "removed session 'broken'.\n"),
            (1, "", "sessions: no session named 'broken'\n"),
        ):
            with self.subTest(expected=expected):
                self.assertEqual(
                    (self._run_sessions_process("rm", "broken"), self._snapshot()),
                    (expected, remaining),
                )

    def test_cli_process_read_only_rm_preserves_session_and_can_retry(self):
        saved = self._saved()
        other = self._saved(command="chat")
        before = self._snapshot()
        original_mode = stat.S_IMODE(self.store.stat().st_mode)
        self.store.chmod(0o555)
        self.addCleanup(self.store.chmod, original_mode)
        self.assertFalse(os.access(self.store, os.W_OK), "fixture must deny writes")
        path = self.store / f"{saved.id}.json"
        denied = PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(path))
        with self.subTest(phase="read-only"):
            self.assertEqual(
                (self._run_sessions_process("rm", saved.id), self._snapshot()),
                (
                    (
                        1,
                        "",
                        f"sessions: cannot delete session '{saved.id}': {denied}\n",
                    ),
                    before,
                ),
            )

        self.store.chmod(original_mode)
        with self.subTest(phase="writable again"):
            self.assertEqual(
                (self._run_sessions_process("rm", saved.id), self._snapshot()),
                (
                    (0, "", f"removed session '{saved.id}'.\n"),
                    {f"{other.id}.json": before[f"{other.id}.json"]},
                ),
            )

    def test_cli_process_empty_default_store_ignores_populated_override(self):
        saved = self._saved()
        before = self._snapshot()
        default_store = self.root / ".config" / "venice" / "sessions"

        # Start a fresh interpreter so the default is derived from the isolated
        # HOME, not the HOME at which this test module imported the CLI.
        for override in (None, ""):
            env = dict(os.environ)
            if override is None:
                env.pop("VENICE_SESSIONS_DIR")
            else:
                env["VENICE_SESSIONS_DIR"] = override
            with mock.patch.dict(os.environ, env, clear=True):
                for args, expected in (
                    (("ls",), (0, "", EMPTY_STORE)),
                    (("ls", "--json"), (0, "[]\n", "")),
                    (
                        ("show", saved.id),
                        (
                            1,
                            "",
                            f"sessions: no session {saved.id!r} in {default_store}\n",
                        ),
                    ),
                    (
                        ("send", saved.id, "hello"),
                        (1, "", f"sessions: no session named {saved.id!r}\n"),
                    ),
                    (
                        ("rm", saved.id),
                        (1, "", f"sessions: no session named {saved.id!r}\n"),
                    ),
                    (("send", "latest", "hello"), (1, "", NO_CODE_SESSION)),
                ):
                    with self.subTest(override=override, args=args):
                        self.assertEqual(
                            (
                                self._run_sessions_process(*args),
                                default_store.exists(),
                                self._snapshot(),
                            ),
                            (expected, False, before),
                        )

    def test_cli_process_default_read_only_store_rejects_rm_and_empty_steer(self):
        self.store = self.root / ".config" / "venice" / "sessions"
        with mock.patch.dict(os.environ, {"VENICE_SESSIONS_DIR": str(self.store)}):
            saved = self._saved()
        path = self.store / f"{saved.id}.json"
        mode = stat.S_IMODE(self.store.stat().st_mode)
        self.store.chmod(0o555)
        self.addCleanup(self.store.chmod, mode)
        self.assertFalse(os.access(self.store, os.W_OK), "fixture must deny writes")
        before = self._snapshot()
        denied = PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(path))

        env = dict(os.environ)
        env.pop("VENICE_SESSIONS_DIR")
        with mock.patch.dict(os.environ, env, clear=True):
            for args, expected in (
                (
                    ("rm", saved.id),
                    (
                        1,
                        "",
                        f"sessions: cannot delete session {saved.id!r}: {denied}\n",
                    ),
                ),
                (
                    ("send", saved.id, "-"),
                    (2, "", "sessions: empty steering message\n"),
                ),
                (("send", "latest", ""), (2, "", "sessions: empty steering message\n")),
            ):
                with self.subTest(args=args):
                    self.assertEqual(
                        (
                            self._run_sessions_process(*args),
                            stat.S_IMODE(self.store.stat().st_mode),
                            self._snapshot(),
                        ),
                        (expected, 0o555, before),
                    )

    def test_switching_session_store_does_not_resolve_or_modify_previous_store(self):
        saved = self._saved()
        mailbox = self.store / saved.id / "mailbox"
        mailbox.mkdir(parents=True)
        (mailbox / "20260101T000000.000000-abcdef.msg").write_bytes(b"keep queued")
        before = self._snapshot()
        empty_store = self.root / "empty-store"
        empty_store.mkdir()

        # An in-process caller can change the override between invocations.
        # Prime discovery in the populated store, then verify that every
        # failure is evaluated against the currently selected empty store.
        with self.subTest(phase="initial"):
            self.assertEqual(
                (self._run("send", "latest", ""), self._snapshot()),
                ((2, "", "sessions: empty steering message\n"), before),
            )
        with mock.patch.dict(os.environ, {"VENICE_SESSIONS_DIR": str(empty_store)}):
            for args, expected in (
                (("ls",), (0, "", EMPTY_STORE)),
                (("ls", "--json"), (0, "[]\n", "")),
                (
                    ("show", saved.id),
                    (1, "", f"sessions: no session {saved.id!r} in {empty_store}\n"),
                ),
                (
                    ("send", saved.id, "hello"),
                    (1, "", f"sessions: no session named {saved.id!r}\n"),
                ),
                (("send", "latest", "hello"), (1, "", NO_CODE_SESSION)),
                (
                    ("rm", saved.id),
                    (1, "", f"sessions: no session named {saved.id!r}\n"),
                ),
            ):
                with self.subTest(args=args):
                    self.assertEqual(
                        (
                            self._run(*args),
                            list(empty_store.iterdir()),
                            self._snapshot(),
                        ),
                        (expected, [], before),
                    )

        # Restoring the override must restore the original target, with its
        # queued message still present, but reject an empty steering request.
        with self.subTest(phase="restored"):
            self.assertEqual(
                (self._run("send", "latest", "-", stdin=" \n"), self._snapshot()),
                ((2, "", "sessions: empty steering message\n"), before),
            )
        with (
            self.subTest(phase="empty again"),
            mock.patch.dict(os.environ, {"VENICE_SESSIONS_DIR": str(empty_store)}),
        ):
            self.assertEqual(
                (
                    self._run("send", "latest", ""),
                    list(empty_store.iterdir()),
                    self._snapshot(),
                ),
                ((1, "", NO_CODE_SESSION), [], before),
            )

    def test_latest_is_a_literal_missing_or_corrupt_id_except_for_send(self):
        self._saved()
        before = self._snapshot()
        missing = (
            (
                ("show", "latest"),
                (1, "", f"sessions: no session 'latest' in {self.store}\n"),
            ),
            (("rm", "latest"), (1, "", "sessions: no session named 'latest'\n")),
            (("send", "latest", ""), (2, "", "sessions: empty steering message\n")),
        )
        for args, expected in missing:
            with self.subTest(state="missing", args=args):
                self.assertEqual(
                    (self._run(*args), self._snapshot()), (expected, before)
                )

        # A corrupt file literally named latest does not override the send
        # selector, but show and rm must still address that exact file.
        path = self.store / "latest.json"
        path.write_bytes(b"")
        corrupt = self._snapshot()
        for args, expected in (
            (
                ("show", "latest"),
                (
                    1,
                    "",
                    f"sessions: invalid session JSON in {path}: Expecting value: line 1 column 1 (char 0)\n",
                ),
            ),
            (("send", "latest", ""), (2, "", "sessions: empty steering message\n")),
        ):
            with self.subTest(state="corrupt", args=args):
                self.assertEqual(
                    (self._run(*args), self._snapshot()), (expected, corrupt)
                )
        self.assertEqual(
            (self._run("rm", "latest"), self._snapshot()),
            ((0, "", "removed session 'latest'.\n"), before),
        )

    def test_relative_store_override_follows_working_directory(self):
        saved = self._saved()
        before = self._snapshot()
        alternate = self.root / "alternate"
        alternate.mkdir()
        alternate_store = alternate / "sessions"
        alternate_store.mkdir()
        empty = (2, "", "sessions: empty steering message\n")

        # The same relative override names different stores after chdir.
        # Neither a previously successful lookup nor a cached absolute
        # path may make a missing session steerable in the new directory.
        with mock.patch.dict(os.environ, {"VENICE_SESSIONS_DIR": "sessions"}):
            os.chdir(self.root)
            with self.subTest(state="original store"):
                self.assertEqual(
                    (self._run("send", saved.id, ""), self._snapshot()), (empty, before)
                )
            os.chdir(alternate)
            for args, expected in (
                (("ls", "--json"), (0, "[]\n", "")),
                (
                    ("show", saved.id),
                    (1, "", f"sessions: no session {saved.id!r} in sessions\n"),
                ),
                (
                    ("send", saved.id, ""),
                    (1, "", f"sessions: no session named {saved.id!r}\n"),
                ),
                (("send", "latest", "hello"), (1, "", NO_CODE_SESSION)),
                (
                    ("rm", saved.id),
                    (1, "", f"sessions: no session named {saved.id!r}\n"),
                ),
            ):
                with self.subTest(args=args):
                    self.assertEqual(
                        (
                            self._run(*args),
                            list(alternate_store.iterdir()),
                            self._snapshot(),
                        ),
                        (expected, [], before),
                    )

            os.chdir(self.root)
            with self.subTest(state="restored original store"):
                self.assertEqual(
                    (self._run("send", "latest", ""), self._snapshot()), (empty, before)
                )

    def test_editor_backups_do_not_resolve_as_saved_sessions(self):
        saved = self._saved()
        path = self.store / f"{saved.id}.json"
        # Editors commonly retain these copies when users repair a bad save.
        # Neither backup has the canonical filename, despite valid JSON bytes.
        backup = path.with_suffix(".json.bak")
        path.rename(backup)
        path.with_suffix(".json~").write_bytes(backup.read_bytes())
        before = self._snapshot()

        for args, expected in (
            (("ls",), (0, "", EMPTY_STORE)),
            (("ls", "--json"), (0, "[]\n", "")),
            (
                ("show", saved.id),
                (1, "", f"sessions: no session {saved.id!r} in {self.store}\n"),
            ),
            (
                ("send", saved.id, "hello"),
                (1, "", f"sessions: no session named {saved.id!r}\n"),
            ),
            (("send", "latest", ""), (1, "", NO_CODE_SESSION)),
            (("rm", saved.id), (1, "", f"sessions: no session named {saved.id!r}\n")),
        ):
            with self.subTest(args=args):
                self.assertEqual(
                    (self._run(*args), self._snapshot()), (expected, before)
                )

    def test_read_only_interrupted_save_remains_corrupt_until_removed(self):
        self.store.mkdir()
        path = self.store / "interrupted.json"
        # A crash midway through writing a string leaves an unterminated
        # document. CRLF line endings are normalized when reporting errors,
        # but neither inspection nor discovery may rewrite the original bytes.
        path.write_bytes(
            b'{\r\n  "command": "code",\r\n  "messages": [{"role": "user", "content": "unfinished'
        )
        before = self._snapshot()
        original_mode = stat.S_IMODE(self.store.stat().st_mode)
        denied = PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(path))
        diagnostic = (
            f"sessions: invalid session JSON in {path}: "
            "Unterminated string starting at: line 3 column 44 (char 66)\n"
        )
        self.store.chmod(0o555)
        try:
            self.assertFalse(os.access(self.store, os.W_OK))
            for args, expected in (
                (("show", "interrupted"), (1, "", diagnostic)),
                (("ls", "--json"), (0, "[]\n", "")),
                (("send", "latest", "hello"), (1, "", NO_CODE_SESSION)),
                (
                    ("rm", "interrupted"),
                    (
                        1,
                        "",
                        f"sessions: cannot delete session 'interrupted': {denied}\n",
                    ),
                ),
            ):
                with self.subTest(args=args):
                    self.assertEqual(
                        (
                            self._run(*args),
                            self._snapshot(),
                            stat.S_IMODE(self.store.stat().st_mode),
                        ),
                        (expected, before, 0o555),
                    )
        finally:
            self.store.chmod(original_mode)

        for args, expected in (
            (("rm", "interrupted"), (0, "", "removed session 'interrupted'.\n")),
            (
                ("show", "interrupted"),
                (1, "", f"sessions: no session 'interrupted' in {self.store}\n"),
            ),
            (
                ("send", "interrupted", "hello"),
                (1, "", "sessions: no session named 'interrupted'\n"),
            ),
        ):
            with self.subTest(args=args):
                self.assertEqual((self._run(*args), self._snapshot()), (expected, {}))

    def test_missing_store_under_read_only_parent_keeps_missing_diagnostics(self):
        parent = self.root / "read-only-parent"
        parent.mkdir()
        retained = parent / "retain.txt"
        retained.write_bytes(b"unrelated data")
        retained_mode = stat.S_IMODE(retained.stat().st_mode)
        self.store = parent / "sessions"
        original_mode = stat.S_IMODE(parent.stat().st_mode)
        parent.chmod(0o555)
        self.addCleanup(parent.chmod, original_mode)
        self.assertFalse(os.access(parent, os.W_OK), "fixture must deny writes")

        # A nonexistent store is empty, not a write failure. Read/manage
        # commands must not try to initialize the store just to report absence.
        with mock.patch.dict(os.environ, {"VENICE_SESSIONS_DIR": str(self.store)}):
            for args, expected in (
                (("ls",), (0, "", EMPTY_STORE)),
                (("ls", "--json"), (0, "[]\n", "")),
                (
                    ("show", "absent"),
                    (1, "", f"sessions: no session 'absent' in {self.store}\n"),
                ),
                (
                    ("send", "absent", "hello"),
                    (1, "", "sessions: no session named 'absent'\n"),
                ),
                (("send", "latest", "hello"), (1, "", NO_CODE_SESSION)),
                (("rm", "absent"), (1, "", "sessions: no session named 'absent'\n")),
            ):
                with self.subTest(args=args):
                    self.assertEqual(
                        (
                            self._run(*args),
                            sorted(path.name for path in parent.iterdir()),
                            retained.read_bytes(),
                            stat.S_IMODE(retained.stat().st_mode),
                            stat.S_IMODE(parent.stat().st_mode),
                        ),
                        (
                            expected,
                            ["retain.txt"],
                            b"unrelated data",
                            retained_mode,
                            0o555,
                        ),
                    )

    def test_empty_steer_preserves_legacy_envelope_and_allows_valid_retry(self):
        self.store.mkdir()
        legacy_id = "legacy-v1"
        path = self.store / f"{legacy_id}.json"
        # A v1 envelope predates the context archive, protected system count,
        # and resolved-model fields. Valid older stores must not be mistaken
        # for corrupt sessions when named sends begin validating envelopes.
        stamp = "2024-01-01T00:00:00+00:00"
        path.write_text(
            json.dumps(
                {
                    "venice_session": 1,
                    "id": legacy_id,
                    "command": "code",
                    "created": stamp,
                    "updated": stamp,
                    "messages": [{"role": "user", "content": "older conversation"}],
                }
            ),
            encoding="utf-8",
        )
        mailbox = self.store / legacy_id / "mailbox"
        mailbox.mkdir(parents=True, mode=0o700)
        mailbox.parent.chmod(0o700)
        mailbox.chmod(0o700)
        queued = mailbox / "20260101T000000.000000-abcdef.msg"
        queued.write_bytes(b"retain queued steer")
        queued.chmod(0o600)
        before = self._snapshot()

        for target in (legacy_id, "latest"):
            for message, stdin in (("", "unused input"), ("-", " \t\n")):
                with self.subTest(target=target, message=message):
                    self.assertEqual(
                        (
                            self._run("send", target, message, stdin=stdin),
                            self._snapshot(),
                        ),
                        ((2, "", "sessions: empty steering message\n"), before),
                    )

        # A real retry is allowed; it appends exactly one message without
        # migrating the legacy envelope or consuming the previous steer.
        result = self._run("send", legacy_id, "continue")
        after = self._snapshot()
        additions = [
            (Path(name).parent, Path(name).suffix, entry)
            for name, entry in after.items()
            if name not in before
        ]
        self.assertEqual(
            (result, {name: after.get(name) for name in before}, additions),
            (
                (
                    0,
                    "",
                    f"queued steering message for session {legacy_id} (2 pending)\n",
                ),
                before,
                [(mailbox.relative_to(self.store), ".msg", (0o600, b"continue"))],
            ),
        )

    def test_protected_count_requires_an_integer_and_a_leading_system_prefix(self):
        saved = self._saved()
        path = self.store / f"{saved.id}.json"
        envelope = saved.to_envelope()
        envelope["messages"] = [
            {"role": "system", "content": "leading system turn"},
            *saved.messages,
            {"role": "system", "content": "later system turn"},
        ]
        invalid = (1, "", "sessions: protected_system_messages is invalid\n")

        # The count describes the consecutive leading system messages, not
        # all system turns, and must be an integer even when 1.0 equals 1.
        for count in (1.0, "1", 2):
            envelope["protected_system_messages"] = count
            path.write_text(json.dumps(envelope), encoding="utf-8")
            before = self._snapshot()
            for args, expected in (
                (("show", saved.id), invalid),
                (("ls",), (0, "", EMPTY_STORE)),
                (("ls", "--json"), (0, "[]\n", "")),
                (("send", "latest", "hello"), (1, "", NO_CODE_SESSION)),
            ):
                with self.subTest(count=count, args=args):
                    self.assertEqual(
                        (self._run(*args), self._snapshot()), (expected, before)
                    )

        # Repair just the count. Both ends of the valid range are saved
        # sessions, so an empty steer fails for its text, not its target.
        for count in (0, 1):
            envelope["protected_system_messages"] = count
            path.write_text(json.dumps(envelope), encoding="utf-8")
            before = self._snapshot()
            for target in (saved.id, "latest"):
                with self.subTest(count=count, target=target):
                    self.assertEqual(
                        (self._run("send", target, ""), self._snapshot()),
                        ((2, "", "sessions: empty steering message\n"), before),
                    )

    def test_named_send_rejects_corrupt_protected_count_before_reading_stdin(self):
        saved = self._saved()
        path = self.store / f"{saved.id}.json"
        envelope = saved.to_envelope()
        envelope["messages"].insert(0, {"role": "system", "content": "fixture"})
        envelope["protected_system_messages"] = 1.0
        path.write_text(json.dumps(envelope), encoding="utf-8")
        before = self._snapshot()

        # Resolving a malformed envelope must fail before reading from a
        # caller that might still be producing its steering message.
        self.assertEqual(
            (
                self._run_with_unconsumed_stdin("send", saved.id, "-"),
                self._snapshot(),
            ),
            (
                (
                    (1, "", "sessions: protected_system_messages is invalid\n"),
                    "keep this input\nnext line\n",
                ),
                before,
            ),
        )

    def test_rm_corrupt_session_preserves_longer_id_after_read_only_failure(self):
        # Model two similar session IDs, one damaged and one still usable.
        # Deletion must select the exact ID, never every matching prefix.
        broken_id = "conversation"
        retained_id = "conversation-retained"
        saved = sessions.new_session(
            "code", messages=[{"role": "user", "content": "retain"}]
        )
        saved.id = retained_id
        sessions.save(saved)
        retained_mailbox = self.store / retained_id / "mailbox"
        retained_mailbox.mkdir(parents=True)
        (retained_mailbox / "20260101T000000.000000-abcdef.msg").write_bytes(
            b"retain queued message"
        )
        retained = self._snapshot()

        path = self.store / f"{broken_id}.json"
        path.write_bytes(b'{"unfinished":')
        broken_mailbox = self.store / broken_id / "mailbox"
        broken_mailbox.mkdir(parents=True)
        (broken_mailbox / "20260101T000000.000000-abcdef.msg").write_bytes(
            b"remove with damaged session"
        )
        before = self._snapshot()
        original_mode = stat.S_IMODE(self.store.stat().st_mode)
        self.store.chmod(0o555)
        try:
            self.assertFalse(os.access(self.store, os.W_OK))
            denied = PermissionError(errno.EACCES, os.strerror(errno.EACCES), str(path))
            self.assertEqual(
                (self._run("rm", broken_id), self._snapshot()),
                (
                    (
                        1,
                        "",
                        f"sessions: cannot delete session {broken_id!r}: {denied}\n",
                    ),
                    before,
                ),
            )
        finally:
            self.store.chmod(original_mode)

        self.assertEqual(
            (self._run("rm", broken_id), self._snapshot()),
            ((0, "", f"removed session {broken_id!r}.\n"), retained),
        )
        # A second rm must not fall through to the longer ID when the exact
        # target is now absent. Its envelope and pending steer survive intact.
        self.assertEqual(
            (self._run("rm", broken_id), self._snapshot()),
            ((1, "", f"sessions: no session named {broken_id!r}\n"), retained),
        )

    def test_scalar_json_is_not_a_saved_session(self):
        self.store.mkdir()
        path = self.store / "scalar.json"
        malformed = (
            1,
            "",
            "sessions: session 'scalar' is malformed (expected an envelope)\n",
        )
        # JSON numbers and booleans are syntactically valid documents but
        # cannot describe a saved session, including falsey scalar values.
        for payload in (b"false", b"true", b"0", b"1.25"):
            path.write_bytes(payload)
            before = self._snapshot()
            for args, expected in (
                (("show", "scalar"), malformed),
                (("ls",), (0, "", EMPTY_STORE)),
                (("ls", "--json"), (0, "[]\n", "")),
                (("send", "latest", "hello"), (1, "", NO_CODE_SESSION)),
                (("send", "scalar", "hello"), malformed),
            ):
                with self.subTest(payload=payload, args=args):
                    self.assertEqual(
                        (self._run(*args), self._snapshot()), (expected, before)
                    )
            with self.subTest(payload=payload, action="remove"):
                self.assertEqual(
                    (self._run("rm", "scalar"), self._snapshot()),
                    ((0, "", "removed session 'scalar'.\n"), {}),
                )
            with self.subTest(payload=payload, action="remove again"):
                self.assertEqual(
                    (self._run("rm", "scalar"), self._snapshot()),
                    ((1, "", "sessions: no session named 'scalar'\n"), {}),
                )

    def test_zero_padded_session_is_corrupt_until_repaired(self):
        saved = self._saved()
        path = self.store / f"{saved.id}.json"
        # A complete envelope followed by zero-filled bytes (for example,
        # after a damaged disk write) is not a valid JSON document. Do not
        # silently strip the padding or treat the file as a steerable session.
        envelope = path.read_bytes()
        path.write_bytes(envelope + b"\n\x00\x00")
        before = self._snapshot()
        prefix = envelope.decode("utf-8") + "\n"
        line = prefix.count("\n") + 1
        diagnostic = (
            f"sessions: invalid session JSON in {path}: Extra data: "
            f"line {line} column 1 (char {len(prefix)})\n"
        )
        for args, expected in (
            (("show", saved.id), (1, "", diagnostic)),
            (("ls",), (0, "", EMPTY_STORE)),
            (("ls", "--json"), (0, "[]\n", "")),
            (("send", "latest", ""), (1, "", NO_CODE_SESSION)),
            (("send", saved.id, ""), (1, "", diagnostic)),
        ):
            with self.subTest(args=args):
                self.assertEqual(
                    (self._run(*args), self._snapshot()), (expected, before)
                )

        # Once the exact bytes are repaired, the target is valid again, but
        # empty input remains an error and cannot create a mailbox.
        path.write_bytes(envelope)
        repaired = self._snapshot()
        for target in (saved.id, "latest"):
            with self.subTest(target=target, phase="repaired"):
                self.assertEqual(
                    (self._run("send", target, ""), self._snapshot()),
                    ((2, "", "sessions: empty steering message\n"), repaired),
                )

    def test_truncated_utf8_session_reports_error_and_can_be_removed(self):
        self.store.mkdir()
        path = self.store / "interrupted.json"
        # An interrupted write can end partway through a multibyte character
        # after a valid envelope prefix, rather than at an invalid start byte.
        prefix = b'{"command":"code","messages":[{"role":"user","content":"'
        path.write_bytes(prefix + b"\xe2\x82")
        offset = len(prefix)
        invalid = (
            1,
            "",
            (
                f"sessions: invalid session JSON in {path}: "
                f"'utf-8' codec can't decode bytes in position {offset}-{offset + 1}: "
                "unexpected end of data\n"
            ),
        )

        for args, expected in (
            (("show", "interrupted"), invalid),
            (("ls",), (0, "", EMPTY_STORE)),
            (("ls", "--json"), (0, "[]\n", "")),
            (("send", "latest", "hello"), (1, "", NO_CODE_SESSION)),
            (("send", "interrupted", "hello"), invalid),
        ):
            before = self._snapshot()
            with self.subTest(args=args, check="diagnostic"):
                self.assertEqual(self._run(*args), expected)
            with self.subTest(args=args, check="store"):
                self.assertEqual(self._snapshot(), before)

        # Deletion is independent of decoding; even this unreadable envelope
        # must be removable and subsequently reported as missing.
        self.assertEqual(
            (self._run("rm", "interrupted"), self._snapshot()),
            ((0, "", "removed session 'interrupted'.\n"), {}),
        )
        self.assertEqual(
            (self._run("rm", "interrupted"), self._snapshot()),
            ((1, "", "sessions: no session named 'interrupted'\n"), {}),
        )

    def test_corrupt_scalar_roles_mixed_with_valid_roles_are_rejected(self):
        saved = self._saved()
        path = self.store / f"{saved.id}.json"
        envelope = saved.to_envelope()
        valid_message = envelope["messages"][0]
        invalid = (
            1,
            "",
            "sessions: transcript must be a JSON list of message objects\n",
        )

        # Unlike list-valued roles, JSON scalar roles are hashable. They
        # still cannot describe a turn and must not reach the show summary
        # (which sorts role names) or qualify the session for steering.
        for role in (None, 0, True):
            envelope["messages"] = [
                valid_message,
                {"role": role, "content": "damaged turn"},
            ]
            path.write_text(json.dumps(envelope), encoding="utf-8")
            for args, expected in (
                (("show", saved.id), invalid),
                (("ls",), (0, "", EMPTY_STORE)),
                (("ls", "--json"), (0, "[]\n", "")),
                (("send", "latest", "hello"), (1, "", NO_CODE_SESSION)),
                (("send", saved.id, "hello"), invalid),
            ):
                before = self._snapshot()
                with self.subTest(role=role, args=args):
                    # Observe real process status and diagnostic, including
                    # whether malformed content produces an uncaught traceback.
                    self.assertEqual(
                        (self._run_sessions_process(*args), self._snapshot()),
                        (expected, before),
                    )

        # Corrupt content must not prevent deleting the requested file.
        for expected in (
            (0, "", f"removed session '{saved.id}'.\n"),
            (1, "", f"sessions: no session named '{saved.id}'\n"),
        ):
            with self.subTest(removal=expected):
                self.assertEqual(
                    (self._run_sessions_process("rm", saved.id), self._snapshot()),
                    (expected, {}),
                )

    def test_non_json_whitespace_does_not_make_corrupt_session_discoverable(self):
        saved = self._saved()
        path = self.store / f"{saved.id}.json"
        envelope = json.dumps(saved.to_envelope())
        # Only space, tab, CR and LF count as whitespace outside a JSON
        # document. A nonbreaking space is not valid JSON padding even
        # though Python's str.strip() would remove it.
        for payload, detail in (
            ("\u00a0" + envelope, "Expecting value: line 1 column 1 (char 0)"),
            (
                envelope + "\u00a0",
                f"Extra data: line 1 column {len(envelope) + 1} (char {len(envelope)})",
            ),
        ):
            path.write_text(payload, encoding="utf-8")
            before = self._snapshot()
            for args, expected in (
                (
                    ("show", saved.id),
                    (1, "", f"sessions: invalid session JSON in {path}: {detail}\n"),
                ),
                (("ls",), (0, "", EMPTY_STORE)),
                (("ls", "--json"), (0, "[]\n", "")),
                (("send", "latest", "hello"), (1, "", NO_CODE_SESSION)),
            ):
                with self.subTest(detail=detail, args=args):
                    self.assertEqual(
                        (self._run(*args), self._snapshot()), (expected, before)
                    )

        # Replacing the damaged padding with legal whitespace makes the
        # same saved code session discoverable, without accepting an empty
        # steering message or touching the on-disk envelope.
        path.write_text(" \t\n" + envelope + "\r\n", encoding="utf-8")
        repaired = self._snapshot()
        self.assertEqual(
            (self._run("send", "latest", ""), self._snapshot()),
            ((2, "", "sessions: empty steering message\n"), repaired),
        )

    def test_empty_steer_uses_only_unread_stdin_and_preserves_queue(self):
        saved = self._saved()
        mailbox = self.store / saved.id / "mailbox"
        mailbox.mkdir(parents=True)
        (mailbox / "20260101T000000.000000-abcdef.msg").write_bytes(
            b"retain queued steer"
        )
        before = self._snapshot()

        # An embedding caller may have already read some of stdin. A stream
        # at EOF or with only blank lines left is empty, even if the consumed
        # prefix contains a perfectly valid steering message.
        for target in (saved.id, "latest"):
            for remaining in ("", " \t\n"):
                with self.subTest(target=target, remaining=remaining):
                    source = io.StringIO("previous input\n" + remaining)
                    source.readline()
                    out, err = io.StringIO(), io.StringIO()
                    with (
                        contextlib.redirect_stdout(out),
                        contextlib.redirect_stderr(err),
                        mock.patch.object(sys, "stdin", source),
                    ):
                        code = cli.main(["sessions", "send", target, "-"])
                    self.assertEqual(
                        (
                            code,
                            out.getvalue(),
                            err.getvalue(),
                            source.read(),
                            self._snapshot(),
                        ),
                        (2, "", "sessions: empty steering message\n", "", before),
                    )

    def test_explicit_null_transcript_is_not_an_empty_message_list(self):
        saved = self._saved()
        path = self.store / f"{saved.id}.json"
        envelope = saved.to_envelope()
        # A persisted transcript must be a list. An explicit JSON null is
        # different from a deliberately saved zero-message conversation.
        envelope["messages"] = None
        path.write_text(json.dumps(envelope), encoding="utf-8")
        before = self._snapshot()
        invalid = (
            1,
            "",
            "sessions: transcript must be a JSON list of message objects\n",
        )
        for args, expected in (
            (("show", saved.id), invalid),
            (("ls",), (0, "", EMPTY_STORE)),
            (("ls", "--json"), (0, "[]\n", "")),
            (("send", "latest", ""), (1, "", NO_CODE_SESSION)),
            (("send", saved.id, ""), invalid),
        ):
            with self.subTest(args=args):
                self.assertEqual(
                    (self._run(*args), self._snapshot()), (expected, before)
                )

        # Repair only the transcript field. Both steering targets should now
        # resolve, but neither may enqueue an empty message.
        envelope["messages"] = []
        path.write_text(json.dumps(envelope), encoding="utf-8")
        repaired = self._snapshot()
        for target in (saved.id, "latest"):
            with self.subTest(target=target, phase="repaired"):
                self.assertEqual(
                    (self._run("send", target, ""), self._snapshot()),
                    ((2, "", "sessions: empty steering message\n"), repaired),
                )

    def test_overflowing_usage_number_is_not_a_saved_session(self):
        self.store.mkdir()
        path = self.store / "broken.json"
        # JSON permits exponent notation, but the session writer rejects
        # non-finite numbers. A syntactically valid number that overflows a
        # Python float on read must not bypass that same persistence contract.
        payload = (
            '{"venice_session":3,"command":"code","messages":[],'
            '"usage":{"total":1e309}}'
        )
        path.write_text(payload, encoding="utf-8")
        before = self._snapshot()
        diagnostic = (
            f"sessions: invalid session JSON in {path}: "
            "non-finite JSON number '1e309' is not permitted\n"
        )
        for args, expected in (
            (("show", "broken"), (1, "", diagnostic)),
            (("ls", "--json"), (0, "[]\n", "")),
            (("send", "latest", ""), (1, "", NO_CODE_SESSION)),
            (("send", "broken", "do not queue"), (1, "", diagnostic)),
        ):
            with self.subTest(args=args):
                self.assertEqual(self._run(*args), expected)
            with self.subTest(args=args, check="store contents"):
                self.assertEqual(self._snapshot(), before)

        # A nearby exponent with a finite value is a valid session. Repair
        # only the number and confirm the empty-message error is reached.
        path.write_text(payload.replace("1e309", "1e308"), encoding="utf-8")
        repaired = self._snapshot()
        for target in ("broken", "latest"):
            with self.subTest(target=target, phase="repaired"):
                self.assertEqual(
                    (self._run("send", target, ""), self._snapshot()),
                    ((2, "", "sessions: empty steering message\n"), repaired),
                )

    def test_reordered_archive_entries_make_session_corrupt_until_repaired(self):
        saved = self._saved_with_archive()
        path = self.store / f"{saved.id}.json"
        original = path.read_bytes()
        envelope = json.loads(original)
        # Both archive entries are individually valid, but their sequence is
        # part of the envelope contract. A reorder must not be auto-repaired.
        envelope["context_archive"].reverse()
        path.write_text(json.dumps(envelope), encoding="utf-8")
        before = self._snapshot()
        invalid = (
            1,
            "",
            "sessions: invalid context archive: context_archive entry 1 has an invalid id\n",
        )
        for args, expected in (
            (("show", saved.id), invalid),
            (("ls",), (0, "", EMPTY_STORE)),
            (("ls", "--json"), (0, "[]\n", "")),
            (("send", "latest", "hello"), (1, "", NO_CODE_SESSION)),
            (("send", saved.id, "hello"), invalid),
        ):
            with self.subTest(args=args):
                self.assertEqual(
                    (self._run(*args), self._snapshot()), (expected, before)
                )

        # Restore just the original envelope, retaining its existing blobs.
        # The same target is now valid, but an empty steer must still fail
        # without modifying any of the restored session data.
        path.write_bytes(original)
        repaired = self._snapshot()
        for target in (saved.id, "latest"):
            with self.subTest(target=target, phase="repaired"):
                self.assertEqual(
                    (self._run("send", target, ""), self._snapshot()),
                    ((2, "", "sessions: empty steering message\n"), repaired),
                )

    def test_legacy_inline_archive_with_changed_message_is_not_steerable(self):
        saved = self._saved()
        path = self.store / f"{saved.id}.json"
        envelope = saved.to_envelope()
        envelope["venice_session"] = 2
        # Version 2 persisted exact messages inline with their metadata.
        # Retain the old digest while changing just the archived message,
        # leaving the active transcript and other envelope fields intact.
        original = {"role": "user", "content": "old archived turn"}
        entry = ContextArchive._entry("ctx-000001", original)
        inline = {
            key: entry[key] for key in ("id", "role", "chars", "sha256", "head", "tail")
        }
        inline["message"] = {"role": "user", "content": "new archived turn"}
        envelope["context_archive"] = [inline]
        path.write_text(json.dumps(envelope), encoding="utf-8")
        before = self._snapshot()
        invalid = (
            1,
            "",
            "sessions: invalid context archive: context_archive entry ctx-000001 has invalid sha256\n",
        )
        for args, expected in (
            (("show", saved.id), invalid),
            (("ls",), (0, "", EMPTY_STORE)),
            (("ls", "--json"), (0, "[]\n", "")),
            (("send", "latest", ""), (1, "", NO_CODE_SESSION)),
            (("send", saved.id, ""), invalid),
        ):
            with self.subTest(args=args):
                self.assertEqual(
                    (self._run(*args), self._snapshot()), (expected, before)
                )

        # Repair only the archived message. This is a valid v2 envelope;
        # both steering targets resolve and reject empty text, without
        # rewriting it to the newer disk-backed format.
        inline["message"] = original
        path.write_text(json.dumps(envelope), encoding="utf-8")
        repaired = self._snapshot()
        for target in (saved.id, "latest"):
            with self.subTest(target=target, phase="repaired"):
                self.assertEqual(
                    (self._run("send", target, ""), self._snapshot()),
                    ((2, "", "sessions: empty steering message\n"), repaired),
                )

    def test_corrupt_archive_name_is_rejected_even_if_falsey(self):
        saved = self._saved_with_archive()
        path = self.store / f"{saved.id}.json"
        original = path.read_bytes()
        invalid = (
            1,
            "",
            "sessions: invalid context archive: context_archive entry ctx-000002 has invalid name\n",
        )
        # The optional archive name may be absent or a string, but an
        # explicit number or boolean must not be silently discarded.
        for name in (0, False, 123):
            envelope = json.loads(original)
            envelope["context_archive"][1]["name"] = name
            path.write_text(json.dumps(envelope), encoding="utf-8")
            before = self._snapshot()
            for args, expected in (
                (("show", saved.id), invalid),
                (("ls",), (0, "", EMPTY_STORE)),
                (("ls", "--json"), (0, "[]\n", "")),
                (("send", "latest", ""), (1, "", NO_CODE_SESSION)),
                (("send", saved.id, ""), invalid),
            ):
                with self.subTest(name=name, args=args):
                    self.assertEqual(
                        (self._run(*args), self._snapshot()), (expected, before)
                    )

        # Restoring the original envelope makes both targets valid again.
        # Rejected empty input must not rewrite the restored archive.
        path.write_bytes(original)
        repaired = self._snapshot()
        for target in (saved.id, "latest"):
            with self.subTest(target=target, phase="repaired"):
                self.assertEqual(
                    (self._run("send", target, ""), self._snapshot()),
                    ((2, "", "sessions: empty steering message\n"), repaired),
                )


if __name__ == "__main__":
    unittest.main()
