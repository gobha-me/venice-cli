"""Memory CLI unhappy paths against isolated project/global stores (#266)."""
import contextlib
import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from venice import cli, config
from venice.commands import _memory


class TestMemoryErrors(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.project = self.root / "project"
        self.project.mkdir()
        (self.project / ".venice").mkdir()
        self.project_store = self.project / ".venice" / "memory"
        self.global_store = self.root / "global"
        self.project_file = self.project_store / config.MEMORY_FILENAME
        self.global_file = self.global_store / config.MEMORY_FILENAME
        env = mock.patch.dict(os.environ, {
            "HOME": str(self.root), "XDG_CONFIG_HOME": str(self.root),
            "VENICE_MEMORY_DIR": str(self.global_store), "VENICE_API_KEY": "test-fake-key",
        })
        env.start()
        self.addCleanup(env.stop)
        previous = Path.cwd()
        os.chdir(self.project)
        self.addCleanup(os.chdir, previous)

    def invoke(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                rc = cli.main(["memory", *args])
            except SystemExit as exc:
                rc = exc.code
        return rc, out.getvalue(), err.getvalue()

    def test_invalid_scope_rejected_by_all_scope_parsers_without_writes(self):
        for action in ("ls", "show", "rm"):
            positional = [] if action == "ls" else ["fixture-note"]
            with self.subTest(action=action):
                rc, out, err = self.invoke(action, *positional, "--scope", "unknown-scope")
                self.assertEqual((rc, out), (2, ""))
                self.assertIn("invalid choice", err)
                self.assertIn("unknown-scope", err)
                self.assertIn("project", err)
                self.assertIn("global", err)
                self.assertFalse(self.project_store.exists())
                self.assertFalse(self.global_store.exists())

    def test_missing_show_and_remove_preserve_both_tiers(self):
        _memory.write_entry("existing", "project fixture", scope="project")
        _memory.write_entry("global-only", "global fixture", scope="global")
        before = self.project_file.read_bytes(), self.global_file.read_bytes()
        self.assertEqual(self.invoke("show", "missing"), (
            1, "", "memory: no note named 'missing'\n",
        ))
        for scope in ("project", "global"):
            with self.subTest(scope=scope):
                self.assertEqual(self.invoke("show", "missing", "--scope", scope), (
                    1, "", "memory: no note named 'missing'\n",
                ))
                self.assertEqual(self.invoke("rm", "missing", "--scope", scope), (
                    1, "", f"memory: no note named 'missing' in {scope}\n",
                ))
        # The default delete scope is project, not the global fallback used by show.
        self.assertEqual(self.invoke("rm", "global-only"), (
            1, "", "memory: no note named 'global-only' in project\n",
        ))
        self.assertEqual((self.project_file.read_bytes(), self.global_file.read_bytes()), before)

    def test_malformed_memory_store_is_warned_on_read_and_never_clobbered(self):
        self.project_store.mkdir()
        _memory.write_entry("global-note", "global fixture", scope="global")
        global_before = self.global_file.read_bytes()
        for raw, warn_suffix, strict_suffix in (
            ("{", ": Expecting property name enclosed in double quotes: line 1 column 2 (char 1)",
             ": Expecting property name enclosed in double quotes: line 1 column 2 (char 1)"),
            ('{"entries":[]}', "", " (expected an object)"),
        ):
            with self.subTest(raw=raw):
                self.project_file.write_text(raw, encoding="utf-8")
                warning = f"venice: ignoring malformed memory store {self.project_file}{warn_suffix}\n"
                self.assertEqual(self.invoke("ls", "--scope", "project"), (0, "", (
                    warning + "no saved memory notes (project). The agent writes them with "
                    "`venice chat --memory` / `venice code --memory`.\n"
                )))
                self.assertEqual(self.invoke("show", "missing", "--scope", "project"), (
                    1, "", warning + "memory: no note named 'missing'\n",
                ))
                self.assertEqual(self.invoke("rm", "missing", "--scope", "project"), (
                    1, "", f"memory: malformed memory store {self.project_file}{strict_suffix}\n",
                ))
                self.assertEqual(self.project_file.read_text(encoding="utf-8"), raw)
                self.assertEqual(self.global_file.read_bytes(), global_before)

    def test_tasks_without_store_return_empty_message_for_every_filter(self):
        _memory.write_entry("existing", "project fixture", scope="project")
        before = self.project_file.read_bytes()
        task_file = self.project_store / config.TASKS_FILENAME
        for flags in ((), ("--status", "pending"), ("--status", "in_progress"),
                      ("--status", "done")):
            with self.subTest(flags=flags):
                self.assertEqual(self.invoke("tasks", *flags), (
                    0, "", "no tasks in this project.\n",
                ))
                self.assertFalse(task_file.exists())
                self.assertEqual(self.project_file.read_bytes(), before)
