"""Offline tests for the on-demand tool-fit harness (#280)."""
import contextlib
import importlib.util
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path
from unittest import mock

from scripts.tool_fit import run as tool_fit
from tests import _drive
from tests import _venice_fake_server as fake
from venice import cli
from venice.client import VeniceClient
from venice.commands import chat


needs_yaml = unittest.skipUnless(importlib.util.find_spec("yaml"), "PyYAML not installed")
needs_openai = unittest.skipUnless(importlib.util.find_spec("openai"), "openai SDK not installed")

TASKS = [
    {
        "id": "images",
        "description": "Export product images in batches.",
        "success_hint": "Save each view with a transparent background.",
    },
    {
        "id": "documents",
        "description": "Find the design archive.",
        "success_hint": "Identify a searchable project folder.",
    },
    {
        "id": "code",
        "description": "Rename a shared helper.",
        "success_hint": "Update every caller.",
    },
]


def answer(can_do, *, missing=(), time_savers=()):
    return {
        "can_do": can_do,
        "missing_tools": [{"key": key, "summary": summary} for key, summary in missing],
        "time_savers": [{"key": key, "summary": summary} for key, summary in time_savers],
    }


class TestToolFitHarness(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.tasks = Path(workspace.name) / "tasks.yaml"
        self.tasks.write_text(json.dumps(TASKS), encoding="utf-8")
        self.output = Path(workspace.name) / "reports"
        self.answers = {
            "code": answer("yes"),
            "images": answer(
                "no",
                missing=[("batch-image-export", "Export each view in one request.")],
                time_savers=[("offline-preview", "Inspect the output without uploading it.")],
            ),
            "documents": answer(
                "limp",
                missing=[("archive-reader", "Read the original design files.")],
                time_savers=[
                    ("batch-image-export", "Export archived views together."),
                    ("project-index", "Find the archive in the project index."),
                ],
            ),
        }
        self.content = None
        self.issues = []
        self.commands = []
        self.failure = None
        self.cost_upper_bound = 0.20
        self.usage = {"prompt_tokens": 200, "completion_tokens": 50}

    def run_command(self, command, *, input=None, **kwargs):
        self.commands.append((command, input))
        program = Path(command[0]).name
        if program == self.failure:
            raise subprocess.CalledProcessError(17, command)
        if program == "gh" and command[1] == "api":
            body = "".join(json.dumps(issue, ensure_ascii=False) + "\n" for issue in self.issues)
        elif program == "venice" and command[1] == "chat":
            body = json.dumps({
                "final": self.content if self.content is not None else json.dumps(self.answers),
                "model": "test-model",
                "tools": ["mcp_docs_search", "venice_web_search", "read_file"],
                "tools_by_command": {
                    "venice chat --tools": ["mcp_docs_search", "venice_web_search"],
                    "venice code": ["read_file"],
                },
                "tool_notes_by_command": {
                    "venice chat --tools": "Citations are off. Enable `--web-citations` to request source URLs.",
                },
                "cost_upper_bound_usd": self.cost_upper_bound,
                "effective_max_spend_usd": 0.22,
                "usage": self.usage,
            })
        else:
            self.fail(f"unexpected subprocess command: {command}")
        return subprocess.CompletedProcess(command, 0, stdout=body)

    def run_harness(self, *options, tasks=True):
        args = ["--output-dir", str(self.output), "--max-spend", "0.25"]
        if tasks:
            args.extend(["--tasks", str(self.tasks)])
        out, err = io.StringIO(), io.StringIO()
        with mock.patch.object(tool_fit.subprocess, "run", side_effect=self.run_command), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            status = tool_fit.main([*args, *options])
        return status, out.getvalue().strip(), err.getvalue()

    def read_report(self, *options, tasks=True):
        status, out, err = self.run_harness(*options, tasks=tasks)
        self.assertEqual(status, 0, err)
        path = Path(out)
        self.assertEqual(path.parent, self.output)
        report = json.loads((path / "report.json").read_text(encoding="utf-8"))
        return path, report

    def test_harness_budget_and_reports_through_chat_cli(self):
        client = VeniceClient("test-fake-key", base_url="https://venice.example.test")
        catalog = {"data": [{
            "id": "probe-model",
            "model_spec": {
                "traits": ["default"],
                "capabilities": {"supportsFunctionCalling": True},
                "availableContextTokens": 10_000,
                "pricing": {"input": {"usd": 2}, "output": {"usd": 5}},
            },
        }]}
        completion = {
            "choices": [{
                "message": {"content": json.dumps(self.answers)},
                "finish_reason": "stop",
            }],
            "usage": {"prompt_tokens": 200, "completion_tokens": 50},
        }
        replies = {("GET", "/models"): catalog, ("POST", "/chat/completions"): completion}

        def request(method, path, **kwargs):
            return 200, "application/json", json.dumps(replies[(method, path)]).encode("utf-8")

        def run_command(command, *, input=None, **kwargs):
            if Path(command[0]).name == "gh":
                return self.run_command(command, input=input, **kwargs)
            self.assertEqual(Path(command[0]).name, "venice")
            out = io.StringIO()
            with mock.patch("sys.stdin", io.StringIO(input)), contextlib.redirect_stdout(out):
                status = cli.main(command[1:])
            if status:
                raise subprocess.CalledProcessError(status, command)
            return subprocess.CompletedProcess(command, status, stdout=out.getvalue())

        def run_with_cap(cap):
            out, err = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                status = tool_fit.main([
                    "--output-dir", str(self.output), "--tasks", str(self.tasks),
                    "--max-spend", cap, "--max-tokens", "1000",
                ])
            return status, out.getvalue().strip(), err.getvalue()

        with mock.patch.object(tool_fit.subprocess, "run", side_effect=run_command), \
                mock.patch.object(chat, "build_client_from_auth", return_value=client), \
                mock.patch.object(chat._openai, "import_openai", return_value=object()), \
                mock.patch.object(chat.userconfig, "load_config", return_value={}), \
                mock.patch.object(chat._index, "discover_store", return_value=None), \
                mock.patch.object(client, "request", side_effect=request) as transport:
            status, out, err = run_with_cap("0.025")
            self.assertEqual(status, 0, err)
            path = Path(out)
            self.assertEqual(path.parent, self.output)
            report = json.loads((path / "report.json").read_text(encoding="utf-8"))
            self.assertEqual(report["cost_upper_bound_usd"], 0.025)
            self.assertEqual(report["effective_max_spend_usd"], 0.025)
            self.assertAlmostEqual(report["usage"]["billed_total"], 0.00065)
            self.assertIn("Estimated completion spend $0.00065 USD.",
                          (path / "report.md").read_text(encoding="utf-8"))
            self.assertTrue((path / "drafts" / "batch-image-export.md").is_file())
            self.assertEqual([call.args for call in transport.call_args_list],
                             [("GET", "/models"), ("POST", "/chat/completions")])
            posted = transport.call_args.kwargs["json_body"]
            self.assertEqual(posted["max_tokens"], 1000)
            self.assertEqual(posted["tool_choice"], "none")
            self.assertIn(TASKS[0]["success_hint"], posted["messages"][1]["content"])

            for cap in ("0.024999", "0.0249999999999999999"):
                with self.subTest(cap=cap):
                    transport.reset_mock()
                    status, out, err = run_with_cap(cap)
                    self.assertNotIn(("POST", "/chat/completions"),
                                     [call.args for call in transport.call_args_list])
                    self.assertNotEqual(status, 0)
                    self.assertEqual(out, "")
                    self.assertIn("--max-spend", err)
                    self.assertEqual(list(self.output.iterdir()), [path])

    @needs_openai
    def test_bundled_tasks_through_real_launcher_and_loopback_api(self):
        # Exercise the actual executable, stdin prompt, stdout envelope and
        # HTTP request, rather than replacing the child with cli.main().
        # No GitHub traffic, real provider, or ambient user configuration.
        tasks = tool_fit.load_tasks(tool_fit.HERE / "tasks.yaml")
        assessments = {task["id"]: answer("yes") for task in tasks}
        assessments["asset-transparent"] = answer(
            "limp", missing=[("batch-export", "Export all views at once.")],
        )
        assessments["asset-audio"] = answer(
            "yes", time_savers=[("batch-export", "Export the generated audio together.")],
        )
        assessments["mcp-lookup"] = answer(
            "no", missing=[("archive-reader", "Read the original documents.")],
        )
        self.issues = [{
            "title": "Archive access", "body": "<!-- tool-fit-gap: archive-reader -->",
        }]
        home = self.tasks.parent / "home"
        project = self.tasks.parent / "project"
        home.mkdir()
        project.mkdir()
        catalog = [{
            "id": "probe-model",
            "model_spec": {
                "traits": ["default"],
                "capabilities": {"supportsFunctionCalling": True},
                "availableContextTokens": 10_000,
                "pricing": {"input": {"usd": 2}, "output": {"usd": 5}},
            },
        }]
        real_run = subprocess.run
        with fake.FakeVenice() as api:
            api.set_models("text", catalog)
            api.reply(json.dumps(assessments))
            env = _drive.build_env(home, base_url=api.base_url)

            def run_command(command, **kwargs):
                if command[0] == "gh":
                    return self.run_command(command, **kwargs)
                self.assertEqual(Path(command[0]).name, "venice")
                self.commands.append((command, kwargs.get("input")))
                return real_run(command, env=env, cwd=project, timeout=20, **kwargs)

            def run_at(cap):
                self.commands.clear()
                out, err = io.StringIO(), io.StringIO()
                with mock.patch.object(tool_fit.subprocess, "run", side_effect=run_command), \
                        contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                    status = tool_fit.main([
                        "--output-dir", str(self.output), "--max-spend", cap,
                        "--max-tokens", "1000",
                    ])
                self.assertEqual([Path(command[0]).name for command, _ in self.commands],
                                 ["gh", "venice"])
                return status, out.getvalue().strip(), err.getvalue()

            # Below the exact catalog bound, the child must stop at the free
            # catalog lookup; even a queued successful answer cannot spend.
            status, out, err = run_at("0.024999")
            self.assertNotEqual(status, 0, err)
            self.assertEqual(out, "")
            self.assertEqual(api.paths, ["/models"])
            self.assertEqual(list(self.output.iterdir()), [])

            # (10,000 * $2 + 1,000 * $5) per million tokens = $0.025.
            status, out, err = run_at("0.025")
            self.assertEqual(status, 0, err)
            self.assertEqual(api.paths, ["/models", "/models", "/chat/completions"])
            payload, = api.bodies("/chat/completions")
            self.assertEqual(payload["model"], "probe-model")
            self.assertEqual(payload["tool_choice"], "none")
            self.assertEqual(payload["max_tokens"], 1000)
            self.assertEqual(payload["venice_parameters"]["enable_web_search"], "off")
            prompt = payload["messages"][1]["content"]
            for task in tasks:
                for value in task.values():
                    self.assertIn(value, prompt)
            path = Path(out)
            report = json.loads((path / "report.json").read_text(encoding="utf-8"))
            self.assertEqual(report["results"], [{**task, **assessments[task["id"]]}
                                                 for task in tasks])
            self.assertEqual(report["effective_max_spend_usd"], 0.025)
            self.assertEqual(report["cost_upper_bound_usd"], 0.025)
            self.assertAlmostEqual(report["usage"]["billed_total"], 0.000037)
            self.assertEqual([draft["key"] for draft in report["draft_issues"]], ["batch-export"])
            self.assertEqual([file.name for file in (path / "drafts").iterdir()], ["batch-export.md"])
            draft = (path / "drafts" / "batch-export.md").read_text(encoding="utf-8")
            self.assertIn('labels: ["tool-gap"]', draft)
            self.assertIn("Export all views at once.", draft)
            self.assertIn("Export the generated audio together.", draft)
            self.assertIn("batch-export", (path / "report.md").read_text(encoding="utf-8"))
            original = {file: file.read_bytes() for file in path.rglob("*") if file.is_file()}

            # If the provider disregards tool_choice, a tool request after the
            # assessment must not execute or replace previously published data.
            api.reply_tool_call("venice_models", {"type": "image"})
            status, out, err = run_at("0.025")
            self.assertNotEqual(status, 0, err)
            self.assertEqual(out, "")
            self.assertEqual(api.paths, ["/models", "/models", "/chat/completions",
                                         "/models", "/chat/completions"])
            self.assertEqual(list(self.output.iterdir()), [path])
            self.assertEqual({file: file.read_bytes() for file in path.rglob("*") if file.is_file()},
                             original)

    def test_writes_reports_and_one_local_draft_per_new_gap(self):
        self.issues = [
            {"title": "Access the archive", "body": "<!-- tool-fit-gap: archive-reader -->"},
            {"title": "[TOOL-GAP] Offline Preview", "body": None},
        ]
        path, report = self.read_report(
            "--model", "test-model", "--max-tokens", "128", "--mcp", "docs", "--mcp", "search"
        )

        self.assertEqual(len(self.commands), 2)
        (issues, _), (chat, prompt) = self.commands
        self.assertIn("--paginate", issues)
        self.assertTrue(any("state=open" in arg for arg in issues))
        self.assertNotIn("--method", issues)
        self.assertIn("--tool-fit", chat)
        self.assertIn("--json", chat)
        for flag, value in (("--max-spend", "0.25"), ("--max-tokens", "128"),
                            ("--model", "test-model")):
            self.assertEqual(chat[chat.index(flag) + 1], value)
        self.assertEqual([chat[i + 1] for i, arg in enumerate(chat) if arg == "--mcp"],
                         ["docs", "search"])
        self.assertEqual(chat[-1], "-")
        self.assertIn("save time", prompt)
        self.assertIn("Save each view with a transparent background.", prompt)

        self.assertEqual(report["model"], "test-model")
        self.assertEqual(report["tools"], ["mcp_docs_search", "venice_web_search", "read_file"])
        self.assertEqual(report["tools_by_command"], {
            "venice chat --tools": ["mcp_docs_search", "venice_web_search"],
            "venice code": ["read_file"],
        })
        search_note = "Citations are off. Enable `--web-citations` to request source URLs."
        self.assertEqual(report["tool_notes_by_command"], {"venice chat --tools": search_note})
        self.assertEqual(report["max_spend_usd"], 0.25)
        self.assertEqual(report["effective_max_spend_usd"], 0.22)
        self.assertEqual(report["cost_upper_bound_usd"], 0.20)
        self.assertEqual(report["usage"]["completion_tokens"], 50)
        self.assertEqual([(row["id"], row["can_do"]) for row in report["results"]],
                         [("images", "no"), ("documents", "limp"), ("code", "yes")])
        self.assertEqual(report["results"][0]["success_hint"],
                         "Save each view with a transparent background.")
        self.assertEqual(report["results"][1]["time_savers"], self.answers["documents"]["time_savers"])

        drafts = report["draft_issues"]
        self.assertCountEqual([draft["key"] for draft in drafts],
                              ["batch-image-export", "project-index"])
        self.assertCountEqual([file.name for file in (path / "drafts").iterdir()],
                              ["batch-image-export.md", "project-index.md"])
        for draft in drafts:
            self.assertEqual(draft["labels"], ["tool-gap"])
            local = (path / "drafts" / (draft["key"] + ".md")).read_text(encoding="utf-8")
            self.assertIn('labels: ["tool-gap"]', local)
            self.assertIn(draft["body"], local)
            self.assertTrue(local.rstrip().endswith("Agent: Codex (gpt-6.2-sol)"))
        export = next(draft for draft in drafts if draft["key"] == "batch-image-export")
        self.assertIn("Export each view in one request.", export["body"])
        self.assertIn("Export archived views together.", export["body"])
        markdown = (path / "report.md").read_text(encoding="utf-8")
        self.assertIn("Effective spend cap $0.22 USD. Requested spend cap $0.25 USD.", markdown)
        self.assertIn(
            "### `venice chat --tools`\n\n`mcp_docs_search`, `venice_web_search`\n\n" + search_note,
            markdown,
        )
        self.assertIn("### `venice code`\n\n`read_file`\n", markdown)
        self.assertIn("Save each view with a transparent background.", markdown)
        self.assertIn("Find the archive in the project index.", markdown)
        self.assertIn("drafts/batch-image-export.md", markdown)

    def test_all_tasks_practical_without_gaps_still_publish_both_reports(self):
        self.answers = {task["id"]: answer("yes") for task in TASKS}

        path, report = self.read_report()

        self.assertEqual([Path(command[0]).name for command, _ in self.commands], ["gh", "venice"])
        self.assertIn("--no-mcp", self.commands[1][0])
        self.assertEqual(report["results"], [{**task, **answer("yes")} for task in TASKS])
        self.assertEqual(report["draft_issues"], [])
        self.assertCountEqual([file.name for file in path.iterdir()], ["report.json", "report.md"])
        markdown = (path / "report.md").read_text(encoding="utf-8")
        for task in TASKS:
            self.assertIn(f"### {task['id']} — yes", markdown)
        self.assertIn("No new gaps to draft.", markdown)
        self.assertEqual(markdown.count("None reported."), 2 * len(TASKS))

    def test_practical_task_time_saver_is_drafted_and_deduplicated_on_next_run(self):
        # A task can be entirely practical and still have a useful tool gap.
        # The emitted draft should identify that gap when subsequently filed.
        self.answers = {task["id"]: answer("yes") for task in TASKS}
        self.answers["code"] = answer(
            "yes", time_savers=[("caller-preview", "Preview the affected callers in one view.")],
        )

        first, report = self.read_report()

        self.assertEqual([row["can_do"] for row in report["results"]], ["yes"] * len(TASKS))
        self.assertEqual([row["key"] for row in report["draft_issues"]], ["caller-preview"])
        draft = report["draft_issues"][0]
        self.assertEqual(draft["labels"], ["tool-gap"])
        self.assertIn("**Time-saver**", draft["body"])
        self.assertIn("Preview the affected callers in one view.", draft["body"])
        local = first / "drafts" / "caller-preview.md"
        original = local.read_bytes()

        # Simulate the operator filing the draft with a more descriptive title.
        # Its generated gap marker, not the original title, must deduplicate it.
        self.issues = [{"title": "Show migration call sites together", "body": draft["body"]}]
        self.commands.clear()
        second, repeated = self.read_report()

        self.assertNotEqual(first, second)
        self.assertEqual(repeated["results"], report["results"])
        self.assertEqual(repeated["draft_issues"], [])
        self.assertFalse((second / "drafts").exists())
        self.assertEqual(local.read_bytes(), original)
        self.assertEqual([Path(command[0]).name for command, _ in self.commands], ["gh", "venice"])

    def test_one_gap_draft_preserves_distinct_evidence_from_the_same_task(self):
        # A missing capability and a practical time-saver can be two facets of
        # the same improvement. Deduplicate the issue, not its distinct evidence.
        key = "batch-image-export"
        missing = "Export every view in one operation."
        saver = "Reuse the selected output format across every view."
        other = "Export archived views together."
        self.answers = {
            "images": answer("limp", missing=[(key, missing)], time_savers=[(key, saver)]),
            "documents": answer("yes", time_savers=[(key, other)]),
            "code": answer("yes"),
        }

        path, report = self.read_report()

        self.assertEqual([draft["key"] for draft in report["draft_issues"]], [key])
        self.assertEqual([file.name for file in (path / "drafts").iterdir()], [key + ".md"])
        self.assertEqual(report["results"], [{**task, **self.answers[task["id"]]} for task in TASKS])
        body = report["draft_issues"][0]["body"]
        local = (path / "drafts" / (key + ".md")).read_text(encoding="utf-8")
        for summary in (missing, saver, other):
            with self.subTest(summary=summary):
                self.assertIn(summary, body)
                self.assertIn(summary, local)

    def test_existing_issue_with_same_draft_title_suppresses_new_draft(self):
        self.issues = [{"title": "Tool gap: batch image export", "body": None}]

        path, report = self.read_report()

        self.assertNotIn("batch-image-export", [draft["key"] for draft in report["draft_issues"]])
        self.assertFalse((path / "drafts" / "batch-image-export.md").exists())

    def test_normalized_issue_titles_match_exact_capabilities_not_related_work(self):
        self.issues = [
            {"title": "ＴＯＯＬ ＧＡＰ: Batch-image EXPORT", "body": None},
            {"title": "feat: Archive reader", "body": None},
            {"title": "Enhancement: Project index", "body": None},
            {"title": "Tool gap: Offline preview rendering speed", "body": None},
        ]

        path, report = self.read_report()

        self.assertEqual([draft["key"] for draft in report["draft_issues"]], ["offline-preview"])
        self.assertEqual([file.name for file in (path / "drafts").iterdir()], ["offline-preview.md"])
        self.assertEqual(report["results"], [{**task, **self.answers[task["id"]]} for task in TASKS])

    def test_normalized_titles_deduplicate_combined_gap_and_feature_prefixes(self):
        # An existing draft may have been triaged under an additional type prefix.
        # Related work with a longer title must not suppress a distinct capability.
        self.issues = [
            {"title": "feat: [Tool-gap] Batch image export", "body": None},
            {"title": "[tool-gap] Enhancement: Archive reader", "body": None},
            {"title": "feat: [tool-gap] Project index performance", "body": None},
        ]

        path, report = self.read_report()

        expected = ["offline-preview", "project-index"]
        self.assertCountEqual([draft["key"] for draft in report["draft_issues"]], expected)
        self.assertCountEqual([file.stem for file in (path / "drafts").iterdir()], expected)
        self.assertEqual(report["results"], [{**task, **self.answers[task["id"]]} for task in TASKS])

    def test_open_issue_deduplicates_each_gap_it_marks(self):
        self.issues = [{
            "title": "Design archive improvements",
            "body": (
                "<!-- tool-fit-gap: archive-reader -->\n\n"
                "Read the original design files.\n\n"
                "<!-- tool-fit-gap: project-index -->\n\n"
                "Make the archive discoverable in project search.\n"
            ),
        }]

        path, report = self.read_report()

        expected = ["batch-image-export", "offline-preview"]
        self.assertCountEqual([draft["key"] for draft in report["draft_issues"]], expected)
        self.assertCountEqual([file.stem for file in (path / "drafts").iterdir()], expected)

    def test_adjacent_issue_gap_markers_deduplicate_each_capability(self):
        archive = "<!-- tool-fit-gap: archive-reader -->"
        index = "<!-- tool-fit-gap: project-index -->"
        for body, tracked in (
            (f"{archive}\n{index}\n", {"archive-reader", "project-index"}),
            (f"{archive} {index}\n", {"archive-reader", "project-index"}),
            (f"```markdown\n{archive} {index}\n```\n", set()),
        ):
            with self.subTest(body=body):
                self.issues = [{"title": "Design archive improvements", "body": body}]

                path, report = self.read_report()

                # Both live markers denote tracked capabilities, regardless
                # of line wrapping. Example markers denote neither.
                expected = {"archive-reader", "project-index",
                            "batch-image-export", "offline-preview"} - tracked
                self.assertCountEqual([draft["key"] for draft in report["draft_issues"]],
                                      expected)
                self.assertCountEqual([file.stem for file in (path / "drafts").iterdir()],
                                      expected)
                self.assertEqual(report["results"],
                                 [{**task, **self.answers[task["id"]]} for task in TASKS])

    def test_all_tracked_gaps_keep_assessments_without_creating_drafts(self):
        self.issues = [
            {"title": "Batch image export", "body": None},
            {"title": "[Tool-Gap] Offline preview", "body": None},
            {"title": "Archive and index improvements", "body": (
                "<!-- tool-fit-gap: archive-reader -->\n\n"
                "<!-- tool-fit-gap: project-index -->\n"
            )},
        ]

        path, report = self.read_report()

        self.assertEqual(report["draft_issues"], [])
        self.assertCountEqual([file.name for file in path.iterdir()], ["report.json", "report.md"])
        self.assertEqual(report["results"], [{**task, **self.answers[task["id"]]} for task in TASKS])
        markdown = (path / "report.md").read_text(encoding="utf-8")
        self.assertIn("`batch-image-export`", markdown)
        self.assertIn("No new gaps to draft.", markdown)

    def test_only_live_issue_markers_suppress_drafts(self):
        self.issues = [{
            "title": "Access the archive",
            "body": (
                "This example shows the issue metadata format.\n\n"
                "````markdown\n"
                "<!-- tool-fit-gap: offline-preview -->\n"
                "```\n"
                "<!-- tool-fit-gap: project-index -->\n"
                "````\n\n"
                "<!-- tool-fit-gap: archive-reader -->\n"
            ),
        }]

        path, report = self.read_report()

        expected = ["batch-image-export", "offline-preview", "project-index"]
        self.assertCountEqual([draft["key"] for draft in report["draft_issues"]], expected)
        self.assertCountEqual([file.stem for file in (path / "drafts").iterdir()], expected)

    def test_code_example_in_issue_list_does_not_mask_live_gap_marker(self):
        self.issues = [{
            "title": "Find projects in the index",
            "body": (
                "An example of the issue marker format:\n\n"
                "- ```markdown\n"
                "  <!-- tool-fit-gap: archive-reader -->\n"
                "  ```\n\n"
                "<!-- tool-fit-gap: project-index -->\n"
            ),
        }]

        path, report = self.read_report()

        expected = ["archive-reader", "batch-image-export", "offline-preview"]
        self.assertCountEqual([draft["key"] for draft in report["draft_issues"]], expected)
        self.assertCountEqual([file.stem for file in (path / "drafts").iterdir()], expected)

    def test_indented_issue_markers_follow_markdown_code_boundary(self):
        for indent in range(5):
            with self.subTest(indent=indent):
                marker = " " * indent + "<!-- tool-fit-gap: archive-reader -->"
                self.issues = [{
                    "title": "Access the archive",
                    "body": "Need access.\n\n" + marker,
                }]

                path, report = self.read_report()

                expect_draft = indent == 4
                self.assertEqual("archive-reader" in {row["key"] for row in report["draft_issues"]},
                                 expect_draft)
                self.assertEqual((path / "drafts" / "archive-reader.md").exists(), expect_draft)

    def test_inline_issue_marker_deduplicates_but_inline_code_example_does_not(self):
        self.issues = [{
            "title": "Design archive access",
            "body": (
                "Track access to the archive. <!-- tool-fit-gap: archive-reader -->\n\n"
                "A separate issue could use `<!-- tool-fit-gap: project-index -->`.\n"
            ),
        }]

        path, report = self.read_report()

        expected = ["batch-image-export", "offline-preview", "project-index"]
        self.assertCountEqual([draft["key"] for draft in report["draft_issues"]], expected)
        self.assertCountEqual([file.stem for file in (path / "drafts").iterdir()], expected)

    def test_unicode_line_separators_in_open_issues_do_not_break_deduplication(self):
        self.issues = [
            {"title": "Tool gap: batch\u0085image export", "body": None},
            {"title": "Access the archive",
             "body": "Legacy archive.\u2028<!-- tool-fit-gap: archive-reader -->"},
        ]

        path, report = self.read_report()

        self.assertCountEqual([draft["key"] for draft in report["draft_issues"]],
                              ["offline-preview", "project-index"])
        self.assertCountEqual([file.name for file in (path / "drafts").iterdir()],
                              ["offline-preview.md", "project-index.md"])

    def test_paginated_gh_output_deduplicates_multiline_issue_records(self):
        # gh api --paginate --jq emits each selected object as pretty-printed
        # JSON, not JSON Lines. The final issue is on the second page. Both
        # title and marker matches must survive the complete listing.
        self.issues = [
            {"title": "Tool gap: Offline Preview", "body": None},
            *[{"title": f"Unrelated issue {i}", "body": "Example: {not a record}\nNext line."}
              for i in range(99)],
            {"title": "Access the design archive", "body": "<!-- tool-fit-gap: archive-reader -->"},
        ]
        run_command = self.run_command

        def paginated_gh(command, **kwargs):
            completed = run_command(command, **kwargs)
            if Path(command[0]).name == "gh":
                self.assertIn("--paginate", command)
                if "--jq" in command:
                    query = command[command.index("--jq") + 1]
                    # An explicit @json projection produces compact strings;
                    # the ordinary object projection uses multiline JSON.
                    indent = None if "@json" in query else 2
                    completed.stdout = "".join(
                        json.dumps(issue, indent=indent) + "\n" for issue in self.issues
                    )
                else:
                    pages = [self.issues[:100], self.issues[100:]]
                    completed.stdout = (json.dumps(pages) if "--slurp" in command else
                                        "\n".join(json.dumps(page) for page in pages))
            return completed

        with mock.patch.object(self, "run_command", side_effect=paginated_gh):
            path, report = self.read_report()

        self.assertEqual([Path(command[0]).name for command, _ in self.commands],
                         ["gh", "venice"])
        expected = ["batch-image-export", "project-index"]
        self.assertCountEqual([draft["key"] for draft in report["draft_issues"]], expected)
        self.assertCountEqual([file.stem for file in (path / "drafts").iterdir()], expected)
        self.assertTrue((path / "report.md").is_file())

    def test_incomplete_issue_stream_never_spends_or_replaces_previous_report(self):
        first, _ = self.read_report()
        original = {file: file.read_bytes() for file in first.rglob("*") if file.is_file()}
        self.commands.clear()
        run_command = self.run_command

        def incomplete_gh(command, **kwargs):
            completed = run_command(command, **kwargs)
            if Path(command[0]).name == "gh":
                # A complete first record is not enough to establish that all
                # open issues were fetched; the following record is truncated.
                completed.stdout = (json.dumps({"title": "Access the archive", "body": None})
                                    + '\n{"title": "Tool gap: offline')
            return completed

        with mock.patch.object(self, "run_command", side_effect=incomplete_gh):
            status, out, err = self.run_harness()

        self.assertEqual(status, 1)
        self.assertEqual(out, "")
        self.assertIn("tool-fit:", err)
        self.assertEqual([Path(command[0]).name for command, _ in self.commands], ["gh"])
        self.assertEqual(list(self.output.iterdir()), [first])
        self.assertEqual({file: file.read_bytes() for file in first.rglob("*") if file.is_file()},
                         original)

    def test_issue_template_comment_does_not_suppress_new_gap(self):
        self.issues = [{
            "title": "Design archive discussion",
            "body": (
                "<!-- Issue template example. Copy this marker only when the issue covers the gap.\n"
                "<!-- tool-fit-gap: archive-reader -->\n\n"
                "This issue discusses where design files are stored.\n\n"
                "<!-- tool-fit-gap: project-index -->\n"
            ),
        }]

        path, report = self.read_report()

        self.assertCountEqual([draft["key"] for draft in report["draft_issues"]],
                              ["archive-reader", "batch-image-export", "offline-preview"])
        self.assertTrue((path / "drafts" / "archive-reader.md").is_file())
        self.assertFalse((path / "drafts" / "project-index.md").exists())

    def test_default_seed_tasks_cover_code_assets_mcp_and_search(self):
        tasks = tool_fit.load_tasks(tool_fit.HERE / "tasks.yaml")
        self.answers = {task["id"]: answer("yes") for task in tasks}

        with mock.patch.dict(sys.modules, {"yaml": None}):
            path, report = self.read_report(tasks=False)

        self.assertEqual(len(report["results"]), 10)
        self.assertEqual({row["id"].split("-", 1)[0] for row in report["results"]},
                         {"code", "asset", "mcp", "search"})
        self.assertTrue(all(row["description"] and row["success_hint"] for row in report["results"]))
        self.assertEqual(report["draft_issues"], [])
        self.assertFalse((path / "drafts").exists())
        self.assertIn("--no-mcp", self.commands[1][0])

    def test_custom_yaml_without_optional_loader_fails_before_spending(self):
        self.tasks.write_text(
            "- id: code\n  description: Rename a shared helper.\n"
            "  success_hint: Update every caller.\n",
            encoding="utf-8",
        )
        self.answers = {"code": answer("yes")}

        with mock.patch.dict(sys.modules, {"yaml": None}):
            status, out, err = self.run_harness()

        self.assertEqual(status, 1, err)
        self.assertEqual(out, "")
        self.assertIn("PyYAML", err)
        self.assertIn("scripts/tool_fit/requirements.txt", err)
        self.assertEqual(self.commands, [])
        self.assertFalse(self.output.exists())

    @needs_yaml
    def test_yaml_tasks_allow_an_explicit_override_of_merged_defaults(self):
        self.tasks.write_text(
            "- <<: {description: Default description., success_hint: Update every caller.}\n"
            "  id: code\n"
            "  description: >-\n"
            "    Rename a shared\n"
            "    helper.\n",
            encoding="utf-8",
        )
        self.answers = {"code": answer("yes")}

        _, report = self.read_report()

        self.assertEqual(report["results"], [{**TASKS[2], **answer("yes")}])
        _, prompt = self.commands[1]
        self.assertIn(TASKS[2]["description"], prompt)
        self.assertIn(TASKS[2]["success_hint"], prompt)

    @needs_yaml
    def test_duplicate_yaml_fields_stop_before_subprocesses(self):
        fields = {
            "explicit": '- id: original\n  "id": code\n  description: Rename a helper.\n',
            "merged": (
                "- id: code\n"
                "  <<:\n"
                "    description: Rename a helper.\n"
                "    description: Create a helper.\n"
            ),
        }
        self.answers = {"code": answer("yes")}
        for case, source in fields.items():
            with self.subTest(case=case):
                self.tasks.write_text(
                    source + "  success_hint: Update every caller.\n", encoding="utf-8",
                )

                status, out, err = self.run_harness()

                self.assertEqual(self.commands, [])
                self.assertEqual(status, 1)
                self.assertEqual(out, "")
                self.assertIn("duplicate mapping key", err)
                self.assertFalse(self.output.exists())

    def test_invalid_task_lists_stop_before_subprocesses(self):
        cases = {
            "empty": ("[]", "nonempty YAML list"),
            "malformed": ("- id: [\n", "YAML"),
            "duplicate": (json.dumps(TASKS + TASKS), "invalid or duplicate id"),
            "missing hint": (
                json.dumps([{"id": "images", "description": "Export product images."}]),
                "requires nonempty id, description, and success_hint",
            ),
        }
        for name, (bad_tasks, error) in cases.items():
            with self.subTest(name=name):
                self.tasks.write_text(bad_tasks, encoding="utf-8")
                status, out, err = self.run_harness()
                self.assertEqual(status, 1)
                self.assertEqual(out, "")
                self.assertIn("tool-fit:", err)
                self.assertIn(error, err)
                self.assertEqual(self.commands, [])
                self.assertFalse(self.output.exists())

    def test_duplicate_fields_in_task_stop_before_subprocesses(self):
        self.tasks.write_text(
            '[{"id": "original", "id": "replacement", "description": "Find the guide.", '
            '"success_hint": "Locate the authoritative source."}]',
            encoding="utf-8",
        )
        self.answers = {"replacement": answer("yes")}

        status, out, err = self.run_harness()

        programs = [Path(command[0]).name for command, _ in self.commands]
        self.assertEqual(programs, [], "an ambiguous task must fail before either subprocess")
        self.assertEqual(status, 1, err)
        self.assertEqual(out, "")
        self.assertIn("tool-fit:", err)
        self.assertFalse(self.output.exists())

    def test_task_text_must_be_writable_in_utf8_before_inference(self):
        task = {**TASKS[2], "description": "Rename the café menu helper. \U0001f4dd"}
        self.answers = {task["id"]: answer("yes")}
        self.tasks.write_text(json.dumps([task]), encoding="utf-8")

        path, report = self.read_report()

        markdown = path / "report.md"
        self.assertEqual(report["results"][0]["description"], task["description"])
        self.assertIn(task["description"], markdown.read_text(encoding="utf-8"))
        previous_markdown = markdown.read_bytes()

        task["description"] += "\ud83d"
        self.tasks.write_text(json.dumps([task]), encoding="utf-8")
        self.commands.clear()

        status, out, err = self.run_harness()

        self.assertNotEqual(status, 0, err)
        self.assertEqual(out, "")
        self.assertEqual(list(self.output.iterdir()), [path])
        self.assertEqual(markdown.read_bytes(), previous_markdown)
        programs = [Path(command[0]).name for command, _ in self.commands]
        self.assertEqual(programs, [], "invalid Unicode must fail before the paid completion")

    def test_invalid_budget_is_rejected_before_subprocesses(self):
        for options in (("--max-spend", "0"), ("--max-spend", "nan"),
                        ("--max-spend", "inf"), ("--max-tokens", "0")):
            with self.subTest(options=options), self.assertRaises(SystemExit) as caught:
                self.run_harness(*options)
            self.assertEqual(caught.exception.code, 2)
        self.assertEqual(self.commands, [])
        self.assertFalse(self.output.exists())

    def test_output_path_that_is_a_file_stops_before_subprocesses(self):
        self.output.write_text("existing file", encoding="utf-8")

        status, out, err = self.run_harness()

        self.assertEqual(status, 1, err)
        self.assertEqual(out, "")
        self.assertIn(str(self.output), err)
        self.assertEqual(self.commands, [])
        self.assertEqual(self.output.read_text(encoding="utf-8"), "existing file")

    def test_unwritable_report_directory_stops_before_paid_probe(self):
        self.output.mkdir()
        mkdir = os.mkdir

        def deny_report_directory_creation(path, *args, **kwargs):
            if self.output in Path(path).parents:
                raise PermissionError("report directory is unwritable")
            return mkdir(path, *args, **kwargs)

        with mock.patch.object(os, "mkdir", side_effect=deny_report_directory_creation):
            status, out, err = self.run_harness()

        self.assertEqual(status, 1, err)
        self.assertEqual(out, "")
        self.assertIn("report directory is unwritable", err)
        self.assertEqual(list(self.output.iterdir()), [])
        self.assertNotIn("venice", [Path(command[0]).name for command, _ in self.commands],
                         "the harness must detect the unusable output directory before inference")

    def test_invalid_model_answers_do_not_publish_reports(self):
        valid = json.dumps(self.answers)
        cases = {
            "truncated JSON": valid[:-1],
            "missing task": json.dumps({"code": self.answers["code"], "images": self.answers["images"]}),
            "extra task": json.dumps({**self.answers, "extra": answer("yes")}),
            "duplicate task": '{"code": {}, ' + valid[1:],
            "duplicate answer field": valid.replace(
                '"can_do": "yes"', '"can_do": "no", "can_do": "yes"', 1,
            ),
            "duplicate capability identity": valid.replace(
                '"key": "batch-image-export"',
                '"key": "project-index", "key": "batch-image-export"', 1,
            ),
            "duplicate capability summary": valid.replace(
                '"summary": "Export each view in one request."',
                '"summary": "Different capability", "summary": "Export each view in one request."',
                1,
            ),
            "invalid status": json.dumps({**self.answers, "code": answer("maybe")}),
            "missing answer field": json.dumps({
                **self.answers, "code": {"can_do": "yes", "missing_tools": []},
            }),
            "extra answer field": json.dumps({
                **self.answers, "code": {**answer("yes"), "notes": "Looks good."},
            }),
            "non-array gaps": json.dumps({
                **self.answers, "code": {**answer("no"), "missing_tools": {}},
            }),
            "invalid capability key": json.dumps({
                **self.answers, "code": answer("no", missing=[("../outside", "Missing capability.")]),
            }),
            "blank capability summary": json.dumps({
                **self.answers, "code": answer("limp", time_savers=[("index", " \n ")]),
            }),
        }
        for name, content in cases.items():
            with self.subTest(name=name):
                self.content = content
                status, out, err = self.run_harness()
                self.assertEqual(status, 1)
                self.assertEqual(out, "")
                self.assertIn("tool-fit:", err)
                self.assertEqual(list(self.output.iterdir()), [])

    def test_capability_key_length_boundary_preserves_published_draft(self):
        key = "export-" + "a" * 73
        summary = "Export the complete image set."
        self.answers["code"] = answer("limp", time_savers=[(key, summary)])

        path, report = self.read_report()

        self.assertIn(key, {draft["key"] for draft in report["draft_issues"]})
        draft = path / "drafts" / f"{key}.md"
        self.assertIn(summary, draft.read_text(encoding="utf-8"))
        previous_draft = draft.read_bytes()

        self.answers["code"] = answer("limp", time_savers=[(key + "a", summary)])
        status, out, err = self.run_harness()

        self.assertEqual(status, 1, err)
        self.assertEqual(out, "")
        self.assertIn("invalid time_savers", err)
        self.assertEqual(list(self.output.iterdir()), [path])
        self.assertEqual(draft.read_bytes(), previous_draft)

    def test_unwritable_model_text_keeps_previous_report_and_drafts(self):
        path, _ = self.read_report()
        previous_files = {file: file.read_bytes() for file in path.rglob("*") if file.is_file()}
        # The escaped surrogate survives JSON decoding but cannot appear in a UTF-8 report.
        self.answers["code"] = answer("limp", time_savers=[("code-preview", "Preview \ud83d")])
        self.commands.clear()

        status, out, err = self.run_harness()

        self.assertEqual(status, 1, err)
        self.assertEqual(out, "")
        self.assertIn("tool-fit:", err)
        self.assertEqual([Path(command[0]).name for command, _ in self.commands], ["gh", "venice"])
        self.assertEqual(list(self.output.iterdir()), [path])
        files = {file: file.read_bytes() for file in path.rglob("*") if file.is_file()}
        self.assertEqual(files, previous_files)

    def test_fenced_model_answer_preserves_summary_as_literal_text(self):
        summary = "Review these examples:\n\n# heading\n[link](https://example.invalid)"
        self.answers["code"] = answer("limp", time_savers=[("code-preview", summary)])
        self.content = f"```json\n{json.dumps(self.answers, indent=2)}\n```"

        path, report = self.read_report()

        code = next(row for row in report["results"] if row["id"] == "code")
        self.assertEqual(code["time_savers"], [{"key": "code-preview", "summary": summary}])
        markdown = (path / "report.md").read_text(encoding="utf-8")
        self.assertIn("\n      # heading\n      [link](https://example.invalid)\n", markdown)
        draft = (path / "drafts" / "code-preview.md").read_text(encoding="utf-8")
        self.assertIn("\n    code — Review these examples: # heading [link](https://example.invalid)\n",
                      draft)

    def test_accepts_fenced_model_answer_with_crlf_line_endings(self):
        assessment = json.dumps(self.answers, indent=2).replace("\n", "\r\n")
        self.content = f"```json\r\n{assessment}\r\n```"

        path, report = self.read_report()

        self.assertEqual([row["can_do"] for row in report["results"]], ["no", "limp", "yes"])
        self.assertTrue((path / "drafts" / "batch-image-export.md").is_file())

    def test_failed_subprocess_does_not_publish_reports_or_retry(self):
        for program, expected_calls in (("gh", ["gh"]), ("venice", ["gh", "venice"])):
            with self.subTest(program=program):
                self.failure = program
                self.commands.clear()
                status, out, err = self.run_harness()
                self.assertEqual(status, 1)
                self.assertEqual(out, "")
                self.assertIn(program, err)
                self.assertEqual([Path(command[0]).name for command, _ in self.commands],
                                 expected_calls)
                self.assertEqual(list(self.output.iterdir()), [])

    def test_invalid_issue_listing_stops_before_paid_probe(self):
        self.issues = [
            {"title": "Access the archive", "body": "<!-- tool-fit-gap: archive-reader -->"},
            {"title": None, "body": None},
        ]

        status, out, err = self.run_harness()

        self.assertEqual([Path(command[0]).name for command, _ in self.commands], ["gh"])
        self.assertEqual(status, 1)
        self.assertEqual(out, "")
        self.assertIn("tool-fit:", err)
        self.assertEqual(list(self.output.iterdir()), [])

    def test_malformed_probe_envelope_never_publishes_or_retries(self):
        first, _ = self.read_report()
        original = {file: file.read_bytes() for file in first.rglob("*") if file.is_file()}
        run_command = self.run_command

        # A successful subprocess exit is not enough: the machine-readable
        # output still has to contain a text assessment before publishing.
        for envelope in (None, [], {}, {"final": None}, {"final": {}}, {"final": 42}):
            with self.subTest(envelope=envelope):
                self.commands.clear()

                def bad_reply(command, **kwargs):
                    completed = run_command(command, **kwargs)
                    if Path(command[0]).name == "venice":
                        completed.stdout = json.dumps(envelope)
                    return completed

                with mock.patch.object(self, "run_command", side_effect=bad_reply):
                    status, out, err = self.run_harness()

                self.assertEqual(status, 1, err)
                self.assertEqual(out, "")
                self.assertIn("tool-fit:", err)
                self.assertEqual([Path(command[0]).name for command, _ in self.commands],
                                 ["gh", "venice"])
                self.assertEqual(list(self.output.iterdir()), [first])
                self.assertEqual({file: file.read_bytes() for file in first.rglob("*") if file.is_file()},
                                 original)

    def test_invalid_tool_inventory_does_not_publish_reports_or_retry(self):
        first, _ = self.read_report()
        original = {file: file.read_bytes() for file in first.rglob("*") if file.is_file()}
        run_command = self.run_command

        cases = {
            "command names must map to tool lists": {
                "tools_by_command": {
                    "venice chat --tools": "mcp_docs_search", "venice code": ["read_file"],
                },
            },
            "command inventory includes an unexposed tool": {
                "tools_by_command": {
                    "venice chat --tools": ["mcp_docs_search", "venice_web_search"],
                    "venice code": ["read_file", "document_preview"],
                },
            },
            "exposed tool belongs to neither command": {
                "tools": ["mcp_docs_search", "venice_web_search", "read_file", "document_preview"],
            },
        }
        for case, inventory in cases.items():
            with self.subTest(case=case):
                self.commands.clear()

                def bad_inventory(command, **kwargs):
                    completed = run_command(command, **kwargs)
                    if Path(command[0]).name == "venice":
                        reply = json.loads(completed.stdout)
                        reply.update(inventory)
                        completed.stdout = json.dumps(reply)
                    return completed

                with mock.patch.object(self, "run_command", side_effect=bad_inventory):
                    status, out, err = self.run_harness()

                self.assertEqual([Path(command[0]).name for command, _ in self.commands],
                                 ["gh", "venice"])
                self.assertNotEqual(status, 0, "invalid tool inventory must not certify a run")
                self.assertEqual(out, "")
                self.assertIn("tool-fit:", err)
                self.assertEqual(list(self.output.iterdir()), [first])
                self.assertEqual({file: file.read_bytes() for file in first.rglob("*") if file.is_file()},
                                 original)

    def test_malformed_usage_container_fails_cleanly_and_preserves_previous_run(self):
        first, _ = self.read_report()
        original = {file: file.read_bytes() for file in first.rglob("*") if file.is_file()}

        # Null is the explicit representation of unavailable usage. Other
        # non-object values cannot supply a trustworthy spend report.
        for usage in ([], "unknown", 42, False):
            with self.subTest(usage=usage):
                self.commands.clear()
                self.usage = usage

                status, out, err = self.run_harness()

                self.assertNotEqual(status, 0, err)
                self.assertEqual(out, "")
                self.assertIn("tool-fit:", err)
                self.assertEqual([Path(command[0]).name for command, _ in self.commands],
                                 ["gh", "venice"])
                self.assertEqual(list(self.output.iterdir()), [first])
                self.assertEqual({file: file.read_bytes() for file in first.rglob("*") if file.is_file()},
                                 original)

    def test_inconsistent_report_spend_limits_do_not_publish_a_successful_run(self):
        first, _ = self.read_report()
        original = {file: file.read_bytes() for file in first.rglob("*") if file.is_file()}
        run_command = self.run_command

        for bound, effective in ((0.23, 0.22), (0.20, 0.26)):
            with self.subTest(bound=bound, effective=effective):
                self.commands.clear()

                def inconsistent_reply(command, **kwargs):
                    completed = run_command(command, **kwargs)
                    if Path(command[0]).name == "venice":
                        reply = json.loads(completed.stdout)
                        reply["cost_upper_bound_usd"] = bound
                        reply["effective_max_spend_usd"] = effective
                        completed.stdout = json.dumps(reply)
                    return completed

                # The run requested $0.25. A quote above the effective cap, or an
                # effective cap above the requested cap, cannot certify that run.
                with mock.patch.object(self, "run_command", side_effect=inconsistent_reply):
                    status, out, err = self.run_harness()

                self.assertEqual([Path(command[0]).name for command, _ in self.commands],
                                 ["gh", "venice"])
                self.assertNotEqual(status, 0, "inconsistent spend limits must not report success")
                self.assertEqual(out, "")
                self.assertIn("spend", err.lower())
                self.assertEqual(list(self.output.iterdir()), [first])
                self.assertEqual({file: file.read_bytes() for file in first.rglob("*") if file.is_file()},
                                 original)

    def test_duplicate_probe_spend_fields_do_not_certify_a_run(self):
        first, _ = self.read_report()
        original = {file: file.read_bytes() for file in first.rglob("*") if file.is_file()}
        run_command = self.run_command

        # In each case a normal JSON decoder retaining the last value would
        # see an apparently affordable run. The earlier value contradicts it.
        # A successful child process must not certify ambiguous cost metadata.
        for field, earlier in (("cost_upper_bound_usd", 0.30),
                               ("effective_max_spend_usd", 0.30)):
            with self.subTest(field=field):
                self.commands.clear()

                def ambiguous_reply(command, **kwargs):
                    completed = run_command(command, **kwargs)
                    if Path(command[0]).name == "venice":
                        completed.stdout = (
                            "{" + json.dumps(field) + ": " + json.dumps(earlier)
                            + ", " + completed.stdout[1:]
                        )
                    return completed

                with mock.patch.object(self, "run_command", side_effect=ambiguous_reply):
                    status, out, err = self.run_harness()

                self.assertEqual([Path(command[0]).name for command, _ in self.commands],
                                 ["gh", "venice"])
                self.assertNotEqual(status, 0, "ambiguous spend metadata must not certify a run")
                self.assertEqual(out, "")
                self.assertIn("tool-fit:", err)
                self.assertEqual(list(self.output.iterdir()), [first])
                self.assertEqual({file: file.read_bytes() for file in first.rglob("*")
                                  if file.is_file()}, original)

    def test_published_report_preserves_exact_catalog_bound_and_caps(self):
        # The subprocess has already established that this exact quote fits.
        # Keep the precision in the report consumers read from disk, not only
        # inside the probe's preflight comparison.
        cap = "0.2129920000000000032768"
        run_command = self.run_command

        def exact_reply(command, **kwargs):
            completed = run_command(command, **kwargs)
            if Path(command[0]).name == "venice":
                reply = json.loads(completed.stdout)
                for key in ("cost_upper_bound_usd", "effective_max_spend_usd"):
                    # Emit JSON numbers rather than strings (json.dumps cannot
                    # encode Decimal directly).
                    reply[key] = cap
                completed.stdout = json.dumps(reply).replace(json.dumps(cap), cap)
            return completed

        with mock.patch.object(self, "run_command", side_effect=exact_reply):
            path, _ = self.read_report("--max-spend", cap)

        report = json.loads((path / "report.json").read_text(encoding="utf-8"),
                            parse_float=Decimal)
        for key in ("max_spend_usd", "effective_max_spend_usd", "cost_upper_bound_usd"):
            with self.subTest(field=key):
                self.assertEqual(report[key], Decimal(cap))

    def test_reported_spend_above_effective_cap_cannot_publish_success(self):
        # The requested cap is $0.25, but a tighter effective cap is $0.22.
        # A priced completion may consume exactly that cap, not a cent more.
        # Even with a valid assessment and catalog bound, over-cap reported
        # usage must not be published as a successful report or draft set.
        self.cost_upper_bound = 0.22
        self.usage = {"prompt_tokens": 200, "completion_tokens": 50,
                      "total": 0.22, "billed_total": 0.22, "unpriced": False}
        first, report = self.read_report()
        self.assertEqual(report["usage"]["billed_total"], 0.22)
        original = {file: file.read_bytes() for file in first.rglob("*") if file.is_file()}

        self.commands.clear()
        self.usage.update(total=0.23, billed_total=0.23)
        status, out, err = self.run_harness()

        self.assertEqual([Path(command[0]).name for command, _ in self.commands], ["gh", "venice"])
        self.assertNotEqual(status, 0, "measured spend exceeds the effective cap")
        self.assertEqual(out, "")
        self.assertIn("spend", err.lower())
        self.assertEqual(list(self.output.iterdir()), [first])
        self.assertEqual({file: file.read_bytes() for file in first.rglob("*") if file.is_file()},
                         original)

    def test_whole_bill_above_cap_cannot_be_hidden_by_main_loop_spend(self):
        # CostLedger.total counts only the main loop; billed_total includes
        # off-loop charges. Even if an implementation accidentally incurs
        # extra charges, the harness must not report a within-cap run merely
        # because the main-loop subtotal fits.
        self.cost_upper_bound = 0.22
        self.usage = {"prompt_tokens": 200, "completion_tokens": 50,
                      "total": 0.20, "billed_total": 0.20, "unpriced": False}
        first, report = self.read_report()
        self.assertEqual(report["usage"]["billed_total"], 0.20)
        original = {file: file.read_bytes() for file in first.rglob("*") if file.is_file()}

        self.commands.clear()
        self.usage["billed_total"] = 0.23
        status, out, err = self.run_harness()

        self.assertEqual([Path(command[0]).name for command, _ in self.commands],
                         ["gh", "venice"])
        self.assertNotEqual(status, 0, "the full bill exceeds the effective $0.22 cap")
        self.assertEqual(out, "")
        self.assertIn("spend", err.lower())
        self.assertEqual(list(self.output.iterdir()), [first])
        self.assertEqual({file: file.read_bytes() for file in first.rglob("*") if file.is_file()},
                         original)

    def test_zero_spend_is_valid_but_negative_spend_values_cannot_publish_success(self):
        # A zero effective cap is possible with a free model and a zero session
        # cap. In contrast, negative prices/caps cannot be a cost certification.
        run_command = self.run_command
        fields = {"cost_upper_bound_usd": 0, "effective_max_spend_usd": 0}
        self.usage = {"prompt_tokens": 200, "completion_tokens": 50,
                      "total": 0, "billed_total": 0, "unpriced": False}

        def spend_reply(command, **kwargs):
            completed = run_command(command, **kwargs)
            if Path(command[0]).name == "venice":
                reply = json.loads(completed.stdout)
                reply.update(fields)
                completed.stdout = json.dumps(reply)
            return completed

        with mock.patch.object(self, "run_command", side_effect=spend_reply):
            first, report = self.read_report()
            self.assertEqual(report["cost_upper_bound_usd"], 0)
            self.assertEqual(report["effective_max_spend_usd"], 0)
            self.assertEqual(report["usage"]["billed_total"], 0)
            original = {file: file.read_bytes() for file in first.rglob("*") if file.is_file()}

            for target, key in ((fields, "cost_upper_bound_usd"),
                                (fields, "effective_max_spend_usd"),
                                (self.usage, "total"),
                                (self.usage, "billed_total")):
                with self.subTest(field=key), mock.patch.dict(target, {key: -0.01}):
                    self.commands.clear()
                    status, out, err = self.run_harness()

                    self.assertEqual([Path(command[0]).name for command, _ in self.commands],
                                     ["gh", "venice"])
                    self.assertNotEqual(status, 0, "negative spend must not certify a run")
                    self.assertEqual(out, "")
                    self.assertIn("spend", err.lower())
                    self.assertEqual(list(self.output.iterdir()), [first])
                    self.assertEqual({file: file.read_bytes() for file in first.rglob("*")
                                      if file.is_file()}, original)

    def test_failed_draft_write_preserves_previously_published_report(self):
        path, _ = self.read_report()
        previous_files = {file: file.read_bytes() for file in path.rglob("*") if file.is_file()}
        self.answers["code"] = answer("limp")
        write_text = Path.write_text

        def fail_draft_write(file, *args, **kwargs):
            if file.name == "project-index.md":
                raise OSError("draft write failed")
            return write_text(file, *args, **kwargs)

        with mock.patch.object(Path, "write_text", new=fail_draft_write):
            status, out, err = self.run_harness()

        self.assertEqual(status, 1)
        self.assertEqual(out, "")
        self.assertIn("draft write failed", err)
        self.assertEqual(list(self.output.iterdir()), [path])
        self.assertEqual({file: file.read_bytes() for file in path.rglob("*") if file.is_file()},
                         previous_files)

    def test_successive_runs_keep_separate_reports_and_drafts(self):
        first, _ = self.read_report()
        first_files = {file: file.read_bytes() for file in first.rglob("*") if file.is_file()}
        self.answers = {task["id"]: answer("yes") for task in TASKS}

        second, report = self.read_report()

        self.assertNotEqual(first, second)
        self.assertCountEqual(self.output.iterdir(), [first, second])
        self.assertEqual(report["draft_issues"], [])
        self.assertFalse((second / "drafts").exists())
        self.assertIn("No new gaps to draft.", (second / "report.md").read_text(encoding="utf-8"))
        self.assertEqual({file: file.read_bytes() for file in first.rglob("*") if file.is_file()},
                         first_files)

    def test_overlapping_runs_publish_only_their_own_reports_and_drafts(self):
        run_command = self.run_command
        second_answers = {task["id"]: answer("yes") for task in TASKS}
        second_answers["code"] = answer(
            "limp", time_savers=[("rename-preview", "Preview the rename.")],
        )
        second_path = None

        def interleave(command, **kwargs):
            nonlocal second_path
            if Path(command[0]).name == "venice":
                with mock.patch.object(self, "run_command", run_command), \
                        mock.patch.object(self, "answers", second_answers):
                    second_path, _ = self.read_report("--max-spend", "0.50")
            return run_command(command, **kwargs)

        with mock.patch.object(self, "run_command", interleave):
            first_path, first_report = self.read_report()

        self.assertIsNotNone(second_path)
        self.assertCountEqual(self.output.iterdir(), [first_path, second_path])
        self.assertEqual(first_report["max_spend_usd"], 0.25)
        second_report = json.loads((second_path / "report.json").read_text(encoding="utf-8"))
        self.assertEqual(second_report["max_spend_usd"], 0.50)
        for path, report, expected in (
            (first_path, first_report, ["batch-image-export", "offline-preview", "archive-reader", "project-index"]),
            (second_path, second_report, ["rename-preview"]),
        ):
            with self.subTest(path=path):
                self.assertCountEqual([draft["key"] for draft in report["draft_issues"]], expected)
                self.assertCountEqual([file.stem for file in (path / "drafts").iterdir()], expected)
                markdown = (path / "report.md").read_text(encoding="utf-8")
                for key in expected:
                    self.assertIn(f"drafts/{key}.md", markdown)

    def test_reports_and_drafts_publish_when_completion_usage_is_missing(self):
        self.usage = None

        path, report = self.read_report()

        self.assertIsNone(report["usage"])
        self.assertEqual(report["cost_upper_bound_usd"], 0.20)
        self.assertEqual(report["effective_max_spend_usd"], 0.22)
        self.assertIn("Completion spend unavailable.",
                      (path / "report.md").read_text(encoding="utf-8"))
        self.assertTrue((path / "drafts" / "archive-reader.md").is_file())

    def test_unpriced_usage_is_distinct_from_reported_zero_spend(self):
        for unpriced, expected in ((True, "Completion spend unavailable."),
                                   (False, "Estimated completion spend $0 USD.")):
            with self.subTest(unpriced=unpriced):
                self.usage = {"prompt_tokens": 200, "completion_tokens": 50,
                              "total": 0.0, "unpriced": unpriced}

                path, report = self.read_report()

                self.assertEqual(report["usage"], self.usage)
                markdown = (path / "report.md").read_text(encoding="utf-8")
                self.assertIn(expected, markdown)
                other = ("Estimated completion spend" if unpriced else "Completion spend unavailable.")
                self.assertNotIn(other, markdown)
                self.assertTrue((path / "drafts" / "batch-image-export.md").is_file())
