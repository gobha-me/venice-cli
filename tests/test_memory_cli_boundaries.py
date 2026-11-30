"""Check scope and malformed-store boundaries through ``python -m venice``."""

import errno
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SOURCE_ROOT = Path(__file__).resolve().parents[1] / "src"
NOTE_TIME = "2026-01-01T00:00:00+00:00"


class TestMemoryCLIBoundaries(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="venice-memory-cli-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.project_store = self.root / "project" / ".venice" / "memory"
        self.global_store = self.root / "global-memory"
        self.workdir = self.root / "project" / "nested"
        home = self.root / "home"
        for directory in (self.project_store, self.global_store, self.workdir, home):
            directory.mkdir(parents=True)
        self.environment = {
            "HOME": str(home),
            "XDG_CONFIG_HOME": str(home / ".config"),
            "XDG_CACHE_HOME": str(home / ".cache"),
            "VENICE_MEMORY_DIR": str(self.global_store),
            "VENICE_API_KEY": "test-fake-key",
            "PYTHONPATH": str(SOURCE_ROOT),
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONNOUSERSITE": "1",
            "PYTHONIOENCODING": "utf-8",
            "PYTHON_COLORS": "0",
            "COLUMNS": "80",
            "LC_ALL": "C",
        }

    def invoke(self, *arguments):
        process = subprocess.run(
            [sys.executable, "-m", "venice", "memory", *arguments],
            cwd=self.workdir,
            env=self.environment,
            capture_output=True,
            check=False,
            encoding="utf-8",
            timeout=10,
        )
        return process.returncode, process.stdout, process.stderr

    def snapshot(self):
        return {
            path.relative_to(self.root): path.read_bytes() if path.is_file() else None
            for path in self.root.rglob("*")
        }

    def write_note(self, store, name, content):
        note = {"content": content, "created": NOTE_TIME, "updated": NOTE_TIME}
        (store / "memory.json").write_text(
            json.dumps({"venice_memory": 1, "entries": {name: note}}), encoding="utf-8"
        )

    def test_list_alias_rejects_case_mismatched_scope(self):
        self.write_note(self.project_store, "project-note", "project body")
        original = self.snapshot()
        diagnostic = (
            "usage: venice memory ls [-h] [--scope {project,global}]\n"
            "venice memory ls: error: argument --scope: invalid choice: 'Project' "
        )
        # CPython releases differ in whether valid choices are quoted.
        self.assertIn(
            self.invoke("list", "--scope=Project"),
            (
                (2, "", diagnostic + "(choose from 'project', 'global')\n"),
                (2, "", diagnostic + "(choose from project, global)\n"),
            ),
        )
        self.assertEqual(self.snapshot(), original)

    def test_show_and_rm_miss_a_note_that_exists_only_in_another_scope(self):
        self.write_note(self.project_store, "project-note", "project body")
        self.write_note(self.global_store, "global-note", "global body")
        original = self.snapshot()
        for arguments, diagnostic in (
            (
                ("show", "global-note", "--scope", "project"),
                "memory: no note named 'global-note'\n",
            ),
            (
                ("show", "project-note", "--scope", "global"),
                "memory: no note named 'project-note'\n",
            ),
            (("rm", "global-note"), "memory: no note named 'global-note' in project\n"),
            (
                ("rm", "global-note", "--scope", "project"),
                "memory: no note named 'global-note' in project\n",
            ),
            (
                ("rm", "project-note", "--scope", "global"),
                "memory: no note named 'project-note' in global\n",
            ),
        ):
            with self.subTest(arguments=arguments):
                self.assertEqual(self.invoke(*arguments), (1, "", diagnostic))
                self.assertEqual(self.snapshot(), original)

    def test_malformed_entries_keep_the_other_tier_readable_and_refuse_removal(self):
        broken = self.project_store / "memory.json"
        broken.write_text('{"venice_memory": 1, "entries": []}', encoding="utf-8")
        self.write_note(self.global_store, "kept-note", "global body")
        original = self.snapshot()
        warning = f"venice: ignoring malformed memory store {broken}\n"
        for arguments, expected in (
            (("ls",), (0, f"kept-note  [global/note]  {NOTE_TIME}\n", warning)),
            (
                ("show", "kept-note"),
                (
                    0,
                    (
                        "name:    kept-note\nscope:   global\ntype:    note\n"
                        f"created: {NOTE_TIME}\nupdated: {NOTE_TIME}\n---\nglobal body\n"
                    ),
                    warning,
                ),
            ),
            (
                ("rm", "kept-note"),
                (
                    1,
                    "",
                    f"memory: malformed memory store {broken} (expected an object)\n",
                ),
            ),
        ):
            with self.subTest(action=arguments[0]):
                self.assertEqual(self.invoke(*arguments), expected)
                self.assertEqual(self.snapshot(), original)

    def test_default_reads_report_both_malformed_stores(self):
        project_path = self.project_store / "memory.json"
        global_path = self.global_store / "memory.json"
        project_path.write_bytes(b"[]")
        global_path.write_bytes(b'{"venice_memory": 1}')
        original = self.snapshot()
        warnings = (
            f"venice: ignoring malformed memory store {project_path}\n"
            f"venice: ignoring malformed memory store {global_path}\n"
        )
        for arguments, code, diagnostic in (
            (
                ("ls",),
                0,
                (
                    "no saved memory notes (project/global). The agent writes them with "
                    "`venice chat --memory` / `venice code --memory`.\n"
                ),
            ),
            (("show", "missing-note"), 1, "memory: no note named 'missing-note'\n"),
        ):
            with self.subTest(action=arguments[0]):
                self.assertEqual(
                    self.invoke(*arguments), (code, "", warnings + diagnostic)
                )
                self.assertEqual(self.snapshot(), original)

    def test_note_store_directory_warns_on_reads_and_blocks_removal(self):
        broken = self.project_store / "memory.json"
        broken.mkdir()
        (broken / "keep.txt").write_bytes(b"keep this directory intact\n")
        self.write_note(self.global_store, "kept-note", "global body")
        original = self.snapshot()
        detail = (
            f"cannot read memory store {broken}: "
            f"[Errno {errno.EISDIR}] Is a directory: {str(broken)!r}"
        )
        for arguments, code, diagnostic in (
            (
                ("ls",),
                0,
                (
                    f"venice: {detail}\n"
                    "no saved memory notes (project). The agent writes them with "
                    "`venice chat --memory` / `venice code --memory`.\n"
                ),
            ),
            (
                ("show", "kept-note"),
                1,
                f"venice: {detail}\nmemory: no note named 'kept-note'\n",
            ),
            (("rm", "kept-note"), 1, f"memory: {detail}\n"),
        ):
            with self.subTest(action=arguments[0]):
                self.assertEqual(
                    self.invoke(*arguments, "--scope", "project"),
                    (code, "", diagnostic),
                )
                self.assertEqual(self.snapshot(), original)

    def test_default_show_falls_back_after_invalid_utf8_in_project_store(self):
        broken = self.project_store / "memory.json"
        broken.write_bytes(b"\xff")
        self.write_note(self.global_store, "kept-note", "global body")
        original = self.snapshot()
        result = self.invoke("show", "kept-note")
        self.assertEqual(self.snapshot(), original)
        self.assertEqual(
            result,
            (
                0,
                (
                    "name:    kept-note\nscope:   global\ntype:    note\n"
                    f"created: {NOTE_TIME}\nupdated: {NOTE_TIME}\n---\nglobal body\n"
                ),
                (
                    f"venice: ignoring malformed memory store {broken}: "
                    "'utf-8' codec can't decode byte 0xff in position 0: invalid start byte\n"
                ),
            ),
        )

    def test_invalid_utf8_is_reported_as_a_malformed_store(self):
        self.write_note(self.project_store, "kept-note", "project body")
        broken = self.global_store / "memory.json"
        broken.write_bytes(b"\xff")
        original = self.snapshot()
        detail = (
            "'utf-8' codec can't decode byte 0xff in position 0: invalid start byte"
        )
        warning = f"venice: ignoring malformed memory store {broken}: {detail}\n"
        for arguments, code, diagnostic in (
            (
                ("ls",),
                0,
                warning + "no saved memory notes (global). The agent writes them with "
                "`venice chat --memory` / `venice code --memory`.\n",
            ),
            (("show", "kept-note"), 1, warning + "memory: no note named 'kept-note'\n"),
            (
                ("rm", "kept-note"),
                1,
                f"memory: malformed memory store {broken}: {detail}\n",
            ),
        ):
            with self.subTest(action=arguments[0]):
                result = self.invoke(*arguments, "--scope", "global")
                self.assertEqual(self.snapshot(), original)
                self.assertEqual(result, (code, "", diagnostic))

    def test_tasks_with_no_task_store_ignores_corrupt_project_notes(self):
        (self.project_store / "memory.json").write_bytes(b"\xff")
        original = self.snapshot()
        self.assertEqual(self.invoke("tasks"), (0, "", "no tasks in this project.\n"))
        self.assertEqual(self.snapshot(), original)

    def test_tasks_does_not_use_global_tasks_when_project_store_is_missing(self):
        task = {"id": "1", "status": "pending", "text": "other project task"}
        (self.global_store / "tasks.json").write_text(
            json.dumps({"venice_tasks": 1, "tasks": [task]}), encoding="utf-8"
        )
        original = self.snapshot()
        self.assertEqual(
            self.invoke("tasks", "--status", "pending"),
            (0, "", "no tasks in this project.\n"),
        )
        self.assertEqual(self.snapshot(), original)

    def test_tasks_does_not_use_parent_tasks_for_a_nested_project(self):
        task = {"id": "1", "status": "pending", "text": "parent project task"}
        (self.project_store / "tasks.json").write_text(
            json.dumps({"venice_tasks": 1, "tasks": [task]}), encoding="utf-8"
        )
        # First establish that the seeded task is visible from this directory.
        self.assertEqual(
            self.invoke("tasks"), (0, "1  [pending]  parent project task\n", "")
        )
        (self.workdir / ".venice").mkdir()
        original = self.snapshot()
        self.assertEqual(self.invoke("tasks"), (0, "", "no tasks in this project.\n"))
        self.assertEqual(self.snapshot(), original)
