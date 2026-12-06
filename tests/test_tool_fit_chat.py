"""Exercise the schema-only tool-fit probe through the chat CLI."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock
from urllib.error import HTTPError

from venice import cli
from venice.client import VeniceAPIError, VeniceClient
from venice.commands import chat
from venice.commands._mcp_client import attach as attach_mcp


ASSESSMENT = json.dumps({
    "docs": {"can_do": "yes", "missing_tools": [], "time_savers": []},
})


class TestToolFitChat(unittest.TestCase):
    def setUp(self):
        server = {"url": "https://docs.example.test/mcp"}
        self.config = {
            "version": 1,
            "mcpServers": {"docs": server},
            "defaults": {"chat": {"mcp": ["docs"]}},
        }
        self.capabilities = {"supportsFunctionCalling": True, "supportsWebSearch": True}
        self.client = mock.create_autospec(VeniceClient, instance=True)
        self.client.api_key = "test-fake-key"
        self.client.get_json.return_value = {"data": [{
            "id": "probe-model",
            "model_spec": {
                "traits": ["default"],
                "capabilities": self.capabilities,
                "availableContextTokens": 8192,
                "pricing": {"input": {"usd": 1}, "output": {"usd": 2}},
            },
        }]}
        self.client.post_json.return_value = {
            "choices": [{"message": {"content": ASSESSMENT}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 41, "completion_tokens": 23},
        }
        patches = contextlib.ExitStack()
        self.addCleanup(patches.close)
        self.build_client = patches.enter_context(mock.patch.object(
            chat, "build_client_from_auth", return_value=self.client,
        ))
        patches.enter_context(mock.patch.object(
            chat.userconfig, "load_config", return_value=self.config,
        ))
        patches.enter_context(mock.patch.object(chat._openai, "import_openai", return_value=object()))
        self.index = patches.enter_context(mock.patch.object(
            chat._code._index, "discover_store", return_value=None,
        ))
        patches.enter_context(mock.patch.object(chat._mcp, "import_mcp", return_value=object()))

        self.mcp_schema = {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        }
        self.mcp_invoke = mock.Mock(return_value={"status": "ok"})
        self.mcp_tool = chat._agent.Tool(
            "docs_find", "Find a document in the connected workspace.", self.mcp_schema,
            self.mcp_invoke,
        )
        self.attach = patches.enter_context(mock.patch.object(
            chat._mcp_client, "attach", return_value=contextlib.nullcontext([self.mcp_tool]),
        ))

    def run_probe(self, *args, prompt="Assess the available schemas.", message="-"):
        out, err = io.StringIO(), io.StringIO()
        with mock.patch("sys.stdin", io.StringIO(prompt)), contextlib.redirect_stdout(out), \
                contextlib.redirect_stderr(err):
            rc = cli.main([
                "chat", "--tool-fit", "--json", "--max-spend", "0.10",
                "--max-tokens", "128", *args, message,
            ])
        return rc, out.getvalue(), err.getvalue()

    def test_sends_one_completion_with_available_code_asset_search_and_mcp_schemas(self):
        self.index.return_value = Path("test-index")
        self.config["defaults"]["code"] = {"assets": True}
        prompt = "Assess whether you can find the official documentation."
        rc, out, err = self.run_probe(
            "--mcp", "docs", "--web-search", "on", "--web-scraping", "--x-search",
            prompt=prompt,
        )

        self.assertEqual(rc, 0, err)
        self.attach.assert_called_once_with([("docs", self.config["mcpServers"]["docs"])])
        self.client.post_json.assert_called_once()
        self.mcp_invoke.assert_not_called()
        route, payload = self.client.post_json.call_args.args
        self.assertEqual(route, "/chat/completions")
        self.assertEqual(payload["model"], "probe-model")
        system, user = payload["messages"]
        self.assertEqual(system["role"], "system")
        self.assertEqual(user, {"role": "user", "content": prompt})
        self.assertEqual(payload["max_tokens"], 128)
        self.assertFalse(payload["stream"])
        self.assertEqual(payload["tool_choice"], "none")
        params = payload["venice_parameters"]
        self.assertEqual(params["enable_web_search"], "off")
        self.assertFalse(params["enable_web_scraping"])
        self.assertFalse(params["enable_x_search"])

        schemas = {row["function"]["name"]: row["function"] for row in payload["tools"]}
        self.assertEqual(len(schemas), len(payload["tools"]))
        self.assertLessEqual(
            {"read_file", "edit_file", "venice_image", "venice_video", "project_search",
             "reindex", "venice_web_search", "docs_find"},
            schemas.keys(),
        )
        self.assertEqual(schemas["docs_find"]["parameters"], self.mcp_schema)

        reply = json.loads(out)
        self.assertEqual(reply["final"], ASSESSMENT)
        self.assertEqual(reply["model"], "probe-model")
        self.assertCountEqual(reply["tools"], schemas.keys())
        inventory = reply["tools_by_command"]
        self.assertIn(json.dumps(inventory), system["content"].splitlines())
        self.assertEqual(set(inventory), {"venice chat --tools", "venice code"})
        chat_tools = set(inventory["venice chat --tools"])
        code_tools = set(inventory["venice code"])
        shared = {"venice_image", "project_search", "reindex"}
        chat_only = {"venice_web_search", "docs_find"}
        code_only = {"read_file", "edit_file", "venice_video"}
        self.assertLessEqual(shared | chat_only, chat_tools)
        self.assertLessEqual(shared | code_only, code_tools)
        self.assertTrue(chat_tools.isdisjoint(code_only))
        self.assertTrue(code_tools.isdisjoint(chat_only))
        self.assertEqual(chat_tools | code_tools, set(schemas))
        self.assertEqual(reply["usage"]["prompt_tokens"], 41)
        self.assertEqual(reply["usage"]["completion_tokens"], 23)
        self.assertEqual(reply["usage"]["tools"], {})

    def test_excludes_unavailable_schemas_and_respects_no_mcp_over_config(self):
        self.capabilities["supportsWebSearch"] = False

        rc, out, err = self.run_probe("--no-mcp")

        self.assertEqual(rc, 0, err)
        self.attach.assert_not_called()
        tools = json.loads(out)["tools"]
        self.assertNotIn("venice_web_search", tools)
        self.assertNotIn("docs_find", tools)
        self.assertNotIn("project_search", tools)
        self.assertNotIn("reindex", tools)
        self.assertNotIn("venice_video", tools)

    def test_reports_native_chat_citations_separately_from_code_search(self):
        self.config["defaults"]["code"] = {"web_search": True}
        search_name = "venice_web_search"
        for options, expected in (
            ((), "Citations are off."),
            (("--web-citations",), "is enabled and requests source URLs."),
        ):
            with self.subTest(options=options):
                self.client.post_json.reset_mock()
                rc, out, err = self.run_probe(
                    "--no-mcp", "--web-search", "on", "--tool", search_name, *options,
                )

                self.assertEqual(rc, 0, err)
                self.client.post_json.assert_called_once()
                payload = self.client.post_json.call_args.args[1]
                params = payload["venice_parameters"]
                self.assertEqual(params["enable_web_search"], "off")
                self.assertNotIn("enable_web_citations", params)
                schema, = payload["tools"]
                self.assertEqual(schema["function"]["name"], search_name)
                self.assertIn("per-command inventory", schema["function"]["description"])
                reply = json.loads(out)
                self.assertEqual(reply["tools_by_command"], {
                    "venice chat --tools": [search_name],
                    "venice code": [search_name],
                })
                notes = reply["tool_notes_by_command"]
                self.assertIn(expected, notes["venice chat --tools"])
                self.assertIn("requests citations", notes["venice code"])
                system_message = payload["messages"][0]["content"]
                for command, note in notes.items():
                    self.assertIn(f"For `{command}`, {note}", system_message.splitlines())

    def test_configured_chat_auto_search_and_code_search_are_independent(self):
        name = "venice_web_search"
        self.config["defaults"]["chat"]["web_search"] = "auto"
        for code_search, flags, expected in (
            (False, (), {"venice chat --tools"}),
            (True, ("--web-search", "off"), {"venice code"}),
            (True, (), {"venice chat --tools", "venice code"}),
            (False, ("--web-search", "off"), set()),
        ):
            with self.subTest(code_search=code_search, flags=flags):
                self.config["defaults"]["code"] = {"web_search": code_search}
                self.client.post_json.reset_mock()

                rc, out, err = self.run_probe("--no-mcp", *flags)

                self.assertEqual(rc, 0, err)
                self.client.post_json.assert_called_once()
                reply = json.loads(out)
                inventory = reply["tools_by_command"]
                self.assertEqual({command for command, tools in inventory.items()
                                  if name in tools}, expected)
                self.assertEqual(set(reply["tool_notes_by_command"]), expected)
                self.assertEqual(name in reply["tools"], bool(expected))
                payload = self.client.post_json.call_args.args[1]
                names = [row["function"]["name"] for row in payload["tools"]]
                self.assertEqual(names.count(name), int(bool(expected)))
                self.assertEqual(payload["tool_choice"], "none")
                self.assertEqual(payload["venice_parameters"]["enable_web_search"], "off")
                if "venice chat --tools" in expected:
                    self.assertIn("--web-search auto",
                                  reply["tool_notes_by_command"]["venice chat --tools"])

    def test_code_search_can_use_separate_search_capable_model(self):
        self.capabilities["supportsWebSearch"] = False
        self.client.get_json.return_value["data"].append({
            "id": "search-model",
            "model_spec": {"capabilities": {"supportsWebSearch": True}},
        })
        self.config["defaults"]["code"] = {
            "web_search": True,
            "web_search_model": "search-model",
        }

        rc, out, err = self.run_probe(
            "--model", "probe-model", "--web-search", "on", "--no-mcp",
            "--tool", "venice_web_search",
        )

        self.assertEqual(rc, 0, err)
        self.client.post_json.assert_called_once()
        payload = self.client.post_json.call_args.args[1]
        self.assertEqual(payload["model"], "probe-model")
        self.assertEqual(payload["venice_parameters"]["enable_web_search"], "off")
        schema, = payload["tools"]
        self.assertEqual(schema["function"]["name"], "venice_web_search")
        reply = json.loads(out)
        self.assertEqual(reply["tools_by_command"], {
            "venice chat --tools": [],
            "venice code": ["venice_web_search"],
        })
        notes = reply["tool_notes_by_command"]
        self.assertEqual(set(notes), {"venice code"})
        self.assertIn("requests citations", notes["venice code"])

    def test_unusable_configured_code_search_model_does_not_hide_native_chat_search(self):
        # Code refuses to start if its enabled auxiliary search model cannot
        # search. Chat search is independently available on the probe model.
        self.client.get_json.return_value["data"].append({
            "id": "no-search-model",
            "model_spec": {"capabilities": {"supportsWebSearch": False}},
        })
        self.config["defaults"]["code"] = {"web_search": True, "assets": True}
        for model in ("no-search-model", "missing-search-model"):
            with self.subTest(model=model):
                self.config["defaults"]["code"]["web_search_model"] = model
                self.client.post_json.reset_mock()

                rc, out, err = self.run_probe("--no-mcp", "--web-search", "on")

                self.assertEqual(rc, 0, err)
                self.assertIn(model, err)
                self.client.post_json.assert_called_once()
                reply = json.loads(out)
                inventory = reply["tools_by_command"]
                self.assertEqual(inventory["venice code"], [])
                self.assertIn("venice_web_search", inventory["venice chat --tools"])
                self.assertCountEqual(reply["tools"], inventory["venice chat --tools"])
                self.assertEqual(set(reply["tool_notes_by_command"]), {"venice chat --tools"})
                payload = self.client.post_json.call_args.args[1]
                self.assertCountEqual([row["function"]["name"] for row in payload["tools"]],
                                      reply["tools"])
                self.assertEqual(payload["tool_choice"], "none")
                self.assertEqual(payload["venice_parameters"]["enable_web_search"], "off")

    def test_explicit_selection_spans_code_chat_and_mcp_schemas(self):
        selected = ["read_file", "venice_image", "docs_find"]

        rc, out, err = self.run_probe(
            "--mcp", "docs", "--tool", "read_file", "--tool", "venice_image",
            "--tool", "docs_find",
        )

        self.assertEqual(rc, 0, err)
        self.client.post_json.assert_called_once()
        payload = self.client.post_json.call_args.args[1]
        self.assertCountEqual([row["function"]["name"] for row in payload["tools"]], selected)
        self.assertCountEqual(json.loads(out)["tools"], selected)
        self.mcp_invoke.assert_not_called()

    def test_explicit_video_selection_adds_schema_only_to_chat_inventory(self):
        self.config["defaults"]["code"] = {"assets": False}

        rc, out, err = self.run_probe("--no-mcp", "--tool", "venice_video")

        self.assertEqual(rc, 0, err)
        self.client.post_json.assert_called_once()
        payload = self.client.post_json.call_args.args[1]
        self.assertEqual([row["function"]["name"] for row in payload["tools"]], ["venice_video"])
        self.assertEqual(payload["tool_choice"], "none")
        self.assertEqual(json.loads(out)["tools_by_command"], {
            "venice chat --tools": ["venice_video"],
            "venice code": [],
        })

    def test_chat_memory_and_browser_schemas_require_their_opt_ins(self):
        for flag, name in (("--memory", "memory_search"), ("--browser", "web_fetch")):
            with self.subTest(tool=name):
                self.client.post_json.reset_mock()
                selection = ("--no-mcp", "--tool", name)

                rc, out, err = self.run_probe(*selection)

                self.client.post_json.assert_not_called()
                self.assertNotEqual(rc, 0)
                self.assertEqual(out, "")
                self.assertIn(name, err)

                rc, out, err = self.run_probe(flag, *selection)

                self.assertEqual(rc, 0, err)
                self.client.post_json.assert_called_once()
                payload = self.client.post_json.call_args.args[1]
                self.assertEqual(payload["tool_choice"], "none")
                self.assertEqual([row["function"]["name"] for row in payload["tools"]], [name])
                self.assertEqual(json.loads(out)["tools_by_command"], {
                    "venice chat --tools": [name],
                    "venice code": [],
                })

    def test_unavailable_index_tool_rejects_entire_selection_before_completion(self):
        for selection in (("--tool", "project_search"),
                          ("--tool", "read_file", "--tool", "project_search")):
            with self.subTest(selection=selection):
                rc, out, err = self.run_probe("--no-mcp", *selection)

                self.client.post_json.assert_not_called()
                self.assertNotEqual(rc, 0)
                self.assertEqual(out, "")
                self.assertIn("unavailable", err)
                self.assertIn("project_search", err)

    def test_unavailable_coding_model_preserves_chat_inventory(self):
        self.client.get_json.return_value["data"].append({
            "id": "plain-model",
            "model_spec": {"capabilities": {"supportsFunctionCalling": False}},
        })
        for model in ("plain-model", "missing-model"):
            with self.subTest(model=model):
                self.config["defaults"]["code"] = {"model": model, "assets": True}
                self.client.post_json.reset_mock()

                rc, out, err = self.run_probe("--no-mcp", "--model", "probe-model")

                self.assertEqual(rc, 0, err)
                self.assertIn(model, err)
                self.client.post_json.assert_called_once()
                payload = self.client.post_json.call_args.args[1]
                self.assertEqual(payload["model"], "probe-model")
                reply = json.loads(out)
                inventory = reply["tools_by_command"]
                self.assertEqual(inventory["venice code"], [])
                self.assertIn("venice_image", inventory["venice chat --tools"])
                self.assertCountEqual(reply["tools"], inventory["venice chat --tools"])
                self.assertCountEqual(
                    [row["function"]["name"] for row in payload["tools"]], reply["tools"],
                )
                self.assertNotIn("read_file", reply["tools"])
                self.assertNotIn("venice_video", reply["tools"])

    def test_missing_coding_root_preserves_chat_inventory(self):
        with tempfile.TemporaryDirectory() as workspace:
            root = Path(workspace) / "configured-root"
            self.config["defaults"]["code"] = {"root": str(root), "assets": True}

            rc, out, err = self.run_probe("--no-mcp")

            self.assertEqual(rc, 0, err)
            self.assertIn(str(root), err)
            self.client.post_json.assert_called_once()
            missing_root = json.loads(out)["tools_by_command"]
            self.assertEqual(missing_root["venice code"], [])
            self.assertIn("venice_image", missing_root["venice chat --tools"])

            root.mkdir()
            self.client.post_json.reset_mock()
            rc, out, err = self.run_probe("--no-mcp")

        self.assertEqual(rc, 0, err)
        self.client.post_json.assert_called_once()
        available_root = json.loads(out)["tools_by_command"]
        self.assertEqual(available_root["venice chat --tools"], missing_root["venice chat --tools"])
        self.assertIn("read_file", available_root["venice code"])
        self.assertIn("venice_video", available_root["venice code"])

    def test_coding_root_environment_fallback_and_config_precedence(self):
        with tempfile.TemporaryDirectory() as workspace:
            valid_root = Path(workspace) / "project"
            valid_root.mkdir()
            invalid_root = Path(workspace) / "not-a-directory"
            invalid_root.write_text("A regular file", encoding="utf-8")
            for env_root, configured_root, coding_available in (
                (valid_root, None, True),
                (invalid_root, None, False),
                (invalid_root, valid_root, True),
                (valid_root, invalid_root, False),
            ):
                with self.subTest(env_root=env_root, configured_root=configured_root):
                    self.config["defaults"]["code"] = (
                        {"root": str(configured_root)} if configured_root else {}
                    )
                    self.client.post_json.reset_mock()
                    with mock.patch.dict("os.environ", {
                        chat.config.ENV_CODE_ROOT: str(env_root),
                    }):
                        rc, out, err = self.run_probe("--no-mcp")

                    self.assertEqual(rc, 0, err)
                    self.client.post_json.assert_called_once()
                    reply = json.loads(out)
                    inventory = reply["tools_by_command"]
                    self.assertIn("venice_image", inventory["venice chat --tools"])
                    if coding_available:
                        self.assertIn("read_file", inventory["venice code"])
                    else:
                        self.assertEqual(inventory["venice code"], [])
                        self.assertIn(str(invalid_root), err)
                    payload = self.client.post_json.call_args.args[1]
                    self.assertCountEqual(
                        [row["function"]["name"] for row in payload["tools"]],
                        set(inventory["venice chat --tools"]) | set(inventory["venice code"]),
                    )

    def test_planner_schemas_and_archive_follow_each_commands_settings(self):
        planner_tools = {"venice_scout", "venice_spawn", "venice_merge", "memory_search", "task_list"}
        archive = "venice_context_archive"
        self.config["defaults"]["code"] = {"planner": False, "compact_loss_policy": "evidence"}

        rc, out, err = self.run_probe("--no-mcp")

        self.assertEqual(rc, 0, err)
        inventory = json.loads(out)["tools_by_command"]
        self.assertTrue(planner_tools.isdisjoint(inventory["venice code"]))
        self.assertIn(archive, inventory["venice code"])
        self.assertNotIn(archive, inventory["venice chat --tools"])

        self.client.post_json.reset_mock()
        self.config["defaults"]["code"] = {"planner": True, "compact_loss_policy": "aggressive"}
        rc, out, err = self.run_probe("--no-mcp", "--compact-loss-policy", "evidence")

        self.assertEqual(rc, 0, err)
        self.client.post_json.assert_called_once()
        inventory = json.loads(out)["tools_by_command"]
        self.assertLessEqual(planner_tools, set(inventory["venice code"]))
        self.assertTrue(planner_tools.isdisjoint(inventory["venice chat --tools"]))
        self.assertIn(archive, inventory["venice chat --tools"])
        self.assertNotIn(archive, inventory["venice code"])
        payload = self.client.post_json.call_args.args[1]
        self.assertCountEqual(
            [row["function"]["name"] for row in payload["tools"]],
            set(inventory["venice chat --tools"]) | set(inventory["venice code"]),
        )

    def test_standalone_code_rails_do_not_imply_planner_or_memory(self):
        for scout, spawn in ((True, False), (False, True), (True, True), (False, False)):
            with self.subTest(scout=scout, spawn=spawn):
                self.config["defaults"]["code"] = {
                    "planner": False, "scout": scout, "spawn": spawn,
                }
                self.client.post_json.reset_mock()

                rc, out, err = self.run_probe("--no-mcp")

                self.assertEqual(rc, 0, err)
                self.client.post_json.assert_called_once()
                reply = json.loads(out)
                inventory = reply["tools_by_command"]
                code_tools = set(inventory["venice code"])
                self.assertEqual("venice_scout" in code_tools, scout)
                self.assertEqual("venice_spawn" in code_tools, spawn)
                self.assertTrue({"venice_merge", "memory_search", "task_list"}.isdisjoint(code_tools))
                self.assertTrue({"venice_scout", "venice_spawn"}.isdisjoint(
                    inventory["venice chat --tools"],
                ))
                payload = self.client.post_json.call_args.args[1]
                self.assertCountEqual([row["function"]["name"] for row in payload["tools"]],
                                      set(inventory["venice chat --tools"]) | code_tools)
                self.assertEqual(payload["tool_choice"], "none")

    def test_review_schema_requires_enabled_config_and_usable_reviewer(self):
        self.client.get_json.return_value["data"].extend([
            {"id": "review-model", "model_spec": {"capabilities": {"supportsFunctionCalling": True}}},
            {"id": "plain-model", "model_spec": {"capabilities": {"supportsFunctionCalling": False}}},
        ])
        for enabled, reviewer, included in (
            (False, "review-model", False),
            (True, "review-model", True),
            (True, "plain-model", False),
            (True, "missing-model", False),
        ):
            with self.subTest(enabled=enabled, reviewer=reviewer):
                self.config["defaults"]["code"] = {"review": enabled, "review_model": reviewer}
                self.client.post_json.reset_mock()

                rc, out, err = self.run_probe("--no-mcp")

                self.assertEqual(rc, 0, err)
                self.client.post_json.assert_called_once()
                payload = self.client.post_json.call_args.args[1]
                names = {row["function"]["name"] for row in payload["tools"]}
                self.assertEqual("venice_review" in names, included)
                self.assertEqual("venice_review" in json.loads(out)["tools"], included)

    def test_mcp_attach_failure_prevents_completion(self):
        self.attach.side_effect = OSError("server unavailable")

        rc, out, err = self.run_probe("--mcp", "docs")

        self.attach.assert_called_once()
        self.client.post_json.assert_not_called()
        self.assertNotEqual(rc, 0)
        self.assertEqual(out, "")
        self.assertIn("server unavailable", err)

    def test_budget_rejection_does_not_attach_configured_mcp_servers(self):
        rc, out, err = self.run_probe("--max-spend", "0.008447", "--yes")

        self.assertEqual(rc, 1, err)
        self.assertEqual(out, "")
        self.assertIn("exceeds --max-spend", err)
        self.attach.assert_not_called()
        self.client.post_json.assert_not_called()

    def test_missing_mcp_sdk_blocks_selected_servers_but_not_local_only_probe(self):
        with mock.patch.object(chat._mcp, "import_mcp", return_value=None) as sdk:
            rc, out, err = self.run_probe("--mcp", "docs")

            self.assertNotEqual(rc, 0, err)
            self.assertEqual(out, "")
            sdk.assert_called_once()
            self.attach.assert_not_called()
            self.client.post_json.assert_not_called()

            sdk.reset_mock()
            rc, out, err = self.run_probe("--no-mcp")

        self.assertEqual(rc, 0, err)
        sdk.assert_not_called()
        self.attach.assert_not_called()
        self.client.post_json.assert_called_once()
        reply = json.loads(out)
        self.assertIn("venice_image", reply["tools_by_command"]["venice chat --tools"])
        self.assertIn("read_file", reply["tools_by_command"]["venice code"])
        self.assertNotIn("docs_find", reply["tools"])

    def test_empty_mcp_inventory_does_not_advertise_stale_remote_tools(self):
        # A successful connection can have no exposed tools. Keep the local
        # inventory usable, but reject an explicit request for an absent tool.
        self.attach.return_value = contextlib.nullcontext([])

        rc, out, err = self.run_probe("--mcp", "docs")

        self.assertEqual(rc, 0, err)
        self.attach.assert_called_once()
        self.client.post_json.assert_called_once()
        payload = self.client.post_json.call_args.args[1]
        reply = json.loads(out)
        inventory = reply["tools_by_command"]
        self.assertIn("venice_image", inventory["venice chat --tools"])
        self.assertIn("read_file", inventory["venice code"])
        self.assertNotIn("docs_find", reply["tools"])
        self.assertCountEqual(
            [row["function"]["name"] for row in payload["tools"]], reply["tools"],
        )
        self.assertEqual(payload["tool_choice"], "none")

        self.client.post_json.reset_mock()
        self.attach.reset_mock()
        rc, out, err = self.run_probe("--mcp", "docs", "--tool", "docs_find")

        self.attach.assert_called_once()
        self.client.post_json.assert_not_called()
        self.assertNotEqual(rc, 0)
        self.assertEqual(out, "")
        self.assertIn("unavailable", err)
        self.assertIn("docs_find", err)
        self.mcp_invoke.assert_not_called()

    def test_unknown_mcp_server_fails_before_attach_or_completion(self):
        rc, out, err = self.run_probe("--mcp", "missing")

        self.attach.assert_not_called()
        self.client.post_json.assert_not_called()
        self.assertNotEqual(rc, 0)
        self.assertEqual(out, "")
        self.assertIn("unknown MCP server 'missing'", err)

    def test_explicit_mcp_selection_replaces_defaults_and_validates_all_names(self):
        archive = {"url": "https://archive.example.test/mcp"}
        self.config["mcpServers"]["archive"] = archive
        # The configured docs server must not be attached if the operator
        # explicitly requests only archive for the probe.
        self.attach.return_value = contextlib.nullcontext([chat._agent.Tool(
            "archive_find", "Find archived documents.", self.mcp_schema, self.mcp_invoke,
        )])

        rc, out, err = self.run_probe("--mcp", "archive")

        self.assertEqual(rc, 0, err)
        self.attach.assert_called_once_with([("archive", archive)])
        self.client.post_json.assert_called_once()
        payload = self.client.post_json.call_args.args[1]
        self.assertEqual(payload["tool_choice"], "none")
        names = [row["function"]["name"] for row in payload["tools"]]
        self.assertIn("archive_find", names)
        self.assertNotIn("docs_find", names)
        inventory = json.loads(out)["tools_by_command"]
        self.assertIn("archive_find", inventory["venice chat --tools"])
        self.assertNotIn("archive_find", inventory["venice code"])
        self.mcp_invoke.assert_not_called()

        self.attach.reset_mock()
        self.client.post_json.reset_mock()
        rc, out, err = self.run_probe("--mcp", "archive", "--mcp", "missing")

        self.assertNotEqual(rc, 0)
        self.assertEqual(out, "")
        self.assertIn("unknown MCP server 'missing'", err)
        self.attach.assert_not_called()
        self.client.post_json.assert_not_called()
        self.mcp_invoke.assert_not_called()

    def test_paginated_mcp_discovery_supplies_all_schemas_before_completion(self):
        def tool(name):
            return SimpleNamespace(name=name, description=name, input_schema=self.mcp_schema)

        first_page = SimpleNamespace(tools=[tool("find")], next_cursor="page-2")
        second_page = SimpleNamespace(tools=[tool("fetch")], next_cursor=None)
        self.attach.side_effect = attach_mcp

        pages = {"success": second_page, "failure": OSError("could not list the second page")}
        for outcome, next_page in pages.items():
            with self.subTest(outcome=outcome):
                session = mock.Mock()
                session.initialize = mock.AsyncMock()
                session.list_tools = mock.AsyncMock(side_effect=[first_page, next_page])
                session.call_tool = mock.AsyncMock()
                session_context = mock.MagicMock()
                session_context.__aenter__.return_value = session
                sdk = SimpleNamespace(ClientSession=mock.Mock(return_value=session_context))
                self.client.post_json.reset_mock()

                with mock.patch.dict("sys.modules", {"mcp": sdk}), mock.patch.object(
                    chat._mcp_client._Bridge, "_open_transport", return_value=(None, None),
                ):
                    rc, out, err = self.run_probe("--mcp", "docs")

                session.call_tool.assert_not_called()
                session_context.__aexit__.assert_awaited_once()
                if outcome == "failure":
                    self.assertEqual(self.client.post_json.call_count, 0,
                                     "the probe attempted inference after incomplete discovery")
                    self.assertNotEqual(rc, 0)
                    self.assertEqual(out, "")
                    self.assertIn("could not list the second page", err)
                else:
                    self.assertEqual(rc, 0, err)
                    self.client.post_json.assert_called_once()
                    payload = self.client.post_json.call_args.args[1]
                    schemas = {row["function"]["name"]: row["function"]["parameters"]
                               for row in payload["tools"]}
                    inventory = json.loads(out)["tools_by_command"]["venice chat --tools"]
                    for name in ("docs__find", "docs__fetch"):
                        self.assertIn(name, inventory)
                        self.assertEqual(schemas[name], self.mcp_schema)
                self.assertEqual(session.list_tools.await_count, 2)

    def test_multiple_mcp_servers_keep_distinct_schemas_and_require_complete_discovery(self):
        # Both servers offer a tool with the same local name, but their
        # capabilities differ. The model must see both, or neither on failure.
        self.config["mcpServers"]["archive"] = {"url": "https://archive.example.test/mcp"}
        archive_schema = {
            "type": "object",
            "properties": {"collection": {"type": "string"}},
            "required": ["collection"],
        }
        descriptors = [
            SimpleNamespace(name="find", description="Find a document", input_schema=self.mcp_schema),
            SimpleNamespace(name="find", description="Find an archived collection",
                            input_schema=archive_schema),
        ]
        self.attach.side_effect = attach_mcp
        for second_server_fails in (False, True):
            with self.subTest(second_server_fails=second_server_fails):
                sessions = []
                contexts = []
                for descriptor in descriptors:
                    session = mock.Mock()
                    session.initialize = mock.AsyncMock()
                    session.list_tools = mock.AsyncMock(return_value=SimpleNamespace(
                        tools=[descriptor], next_cursor=None,
                    ))
                    session.call_tool = mock.AsyncMock()
                    context = mock.MagicMock()
                    context.__aenter__.return_value = session
                    sessions.append(session)
                    contexts.append(context)
                if second_server_fails:
                    sessions[1].list_tools.side_effect = OSError("archive discovery unavailable")
                sdk = SimpleNamespace(ClientSession=mock.Mock(side_effect=contexts))
                self.client.post_json.reset_mock()

                with mock.patch.dict("sys.modules", {"mcp": sdk}), mock.patch.object(
                    chat._mcp_client._Bridge, "_open_transport", return_value=(None, None),
                ):
                    rc, out, err = self.run_probe("--mcp", "docs", "--mcp", "archive")

                for session, context in zip(sessions, contexts):
                    session.initialize.assert_awaited_once()
                    session.list_tools.assert_awaited_once()
                    session.call_tool.assert_not_called()
                    context.__aexit__.assert_awaited_once()
                if second_server_fails:
                    self.client.post_json.assert_not_called()
                    self.assertNotEqual(rc, 0)
                    self.assertEqual(out, "")
                    self.assertIn("archive discovery unavailable", err)
                else:
                    self.assertEqual(rc, 0, err)
                    self.client.post_json.assert_called_once()
                    payload = self.client.post_json.call_args.args[1]
                    self.assertEqual(payload["tool_choice"], "none")
                    schemas = {row["function"]["name"]: row["function"]["parameters"]
                               for row in payload["tools"]}
                    inventory = json.loads(out)["tools_by_command"]
                    for name, schema in (("docs__find", self.mcp_schema),
                                         ("archive__find", archive_schema)):
                        self.assertEqual(schemas[name], schema)
                        self.assertIn(name, inventory["venice chat --tools"])
                        self.assertNotIn(name, inventory["venice code"])
                    self.assertEqual(len(schemas), len(payload["tools"]))

    def test_mcp_names_that_collide_after_sanitization_keep_distinct_schemas(self):
        # Both discovery results become "design_docs__find" before the MCP
        # bridge resolves the collision. The assessment needs both real
        # capabilities, not two identical names or an overwritten schema.
        self.config["mcpServers"] = {
            "design.docs": {"url": "https://design.example.test/mcp"},
            "design_docs": {"url": "https://archive.example.test/mcp"},
        }
        descriptions = ("Find the current design document", "Find an archived design document")
        schemas = (
            self.mcp_schema,
            {
                "type": "object",
                "properties": {"archive": {"type": "object", "properties": {
                    "year": {"type": "integer"}, "collection": {"type": "string"},
                }, "required": ["year", "collection"]}},
                "required": ["archive"],
            },
        )
        sessions, contexts = [], []
        for description, schema in zip(descriptions, schemas):
            session = mock.Mock()
            session.initialize = mock.AsyncMock()
            session.list_tools = mock.AsyncMock(return_value=SimpleNamespace(
                tools=[SimpleNamespace(name="find", description=description, input_schema=schema)],
                next_cursor=None,
            ))
            session.call_tool = mock.AsyncMock()
            context = mock.MagicMock()
            context.__aenter__.return_value = session
            sessions.append(session)
            contexts.append(context)
        self.attach.side_effect = attach_mcp
        sdk = SimpleNamespace(ClientSession=mock.Mock(side_effect=contexts))

        with mock.patch.dict("sys.modules", {"mcp": sdk}), mock.patch.object(
            chat._mcp_client._Bridge, "_open_transport", return_value=(None, None),
        ):
            rc, out, err = self.run_probe("--mcp", "design.docs", "--mcp", "design_docs")

        self.assertEqual(rc, 0, err)
        self.client.post_json.assert_called_once()
        payload = self.client.post_json.call_args.args[1]
        self.assertEqual(payload["tool_choice"], "none")
        functions = [row["function"] for row in payload["tools"]]
        self.assertEqual(len({function["name"] for function in functions}), len(functions))
        inventory = json.loads(out)["tools_by_command"]
        names = []
        for description, schema in zip(descriptions, schemas):
            function, = [function for function in functions if function["description"] == description]
            names.append(function["name"])
            self.assertEqual(function["parameters"], schema)
            self.assertIn(function["name"], inventory["venice chat --tools"])
            self.assertNotIn(function["name"], inventory["venice code"])
        self.assertEqual(len(set(names)), 2)
        for session, context in zip(sessions, contexts):
            session.list_tools.assert_awaited_once()
            session.call_tool.assert_not_called()
            context.__aexit__.assert_awaited_once()

    def test_repeated_mcp_selection_does_not_create_duplicate_capabilities(self):
        # A repeated flag must not make the same server look like a second
        # independent source of tools or open a redundant MCP connection.
        sessions, contexts = [], []
        for _ in range(2):
            session = mock.Mock()
            session.initialize = mock.AsyncMock()
            session.list_tools = mock.AsyncMock(return_value=SimpleNamespace(
                tools=[SimpleNamespace(name="find", description="Find a document",
                                       input_schema=self.mcp_schema)],
                next_cursor=None,
            ))
            session.call_tool = mock.AsyncMock()
            context = mock.MagicMock()
            context.__aenter__.return_value = session
            sessions.append(session)
            contexts.append(context)
        self.attach.side_effect = attach_mcp
        sdk = SimpleNamespace(ClientSession=mock.Mock(side_effect=contexts))

        with mock.patch.dict("sys.modules", {"mcp": sdk}), mock.patch.object(
            chat._mcp_client._Bridge, "_open_transport", return_value=(None, None),
        ):
            rc, out, err = self.run_probe("--mcp", "docs", "--mcp", "docs")

        self.assertEqual(rc, 0, err)
        self.client.post_json.assert_called_once()
        payload = self.client.post_json.call_args.args[1]
        self.assertEqual(payload["tool_choice"], "none")
        for session in sessions:
            session.call_tool.assert_not_called()
        functions = [row["function"] for row in payload["tools"]]
        discovered = [function for function in functions if function["name"].startswith("docs__")]
        self.assertEqual([function["name"] for function in discovered], ["docs__find"])
        self.assertEqual(discovered[0]["parameters"], self.mcp_schema)
        inventory = json.loads(out)["tools_by_command"]["venice chat --tools"]
        self.assertEqual([name for name in inventory if name.startswith("docs__")], ["docs__find"])
        sdk.ClientSession.assert_called_once()
        sessions[0].list_tools.assert_awaited_once()
        sessions[1].list_tools.assert_not_called()
        contexts[0].__aexit__.assert_awaited_once()

    def test_tool_call_returned_by_provider_is_never_dispatched(self):
        self.client.post_json.return_value["choices"][0]["message"]["tool_calls"] = [{
            "id": "call-1",
            "type": "function",
            "function": {"name": "docs_find", "arguments": '{"query":"onboarding"}'},
        }]

        rc, out, err = self.run_probe("--mcp", "docs")

        self.client.post_json.assert_called_once()
        self.mcp_invoke.assert_not_called()
        self.assertNotEqual(rc, 0)
        self.assertEqual(out, "")
        self.assertIn("complete text answer", err)

    def test_local_paid_and_coding_calls_are_not_dispatched_even_with_yes(self):
        # The reference schemas include paid tools and mutating coding tools.
        # Auto-confirm must not turn the evaluation into an actual task run.
        for name, arguments in (
            ("venice_image", {"prompt": "A blue circle."}),
            ("write_file", {"path": "example.txt", "content": "new text"}),
        ):
            with self.subTest(name=name), mock.patch.object(
                chat._mcp, "image_tool", autospec=True,
            ) as image, mock.patch.object(chat._code, "write_file", autospec=True) as write:
                self.client.post_json.reset_mock()
                self.client.post_json.return_value["choices"] = [{
                    "message": {"content": ASSESSMENT, "tool_calls": [{
                        "id": "call-1", "type": "function",
                        "function": {"name": name, "arguments": json.dumps(arguments)},
                    }]},
                    "finish_reason": "tool_calls",
                }]

                rc, out, err = self.run_probe("--no-mcp", "--tool", name, "--yes")

                self.client.post_json.assert_called_once()
                payload = self.client.post_json.call_args.args[1]
                self.assertEqual(payload["tool_choice"], "none")
                self.assertEqual([row["function"]["name"] for row in payload["tools"]], [name])
                image.assert_not_called()
                write.assert_not_called()
                self.assertNotEqual(rc, 0)
                self.assertEqual(out, "")
                self.assertIn("complete text answer", err)

    def test_tool_call_finish_reason_cannot_pass_as_an_assessment(self):
        for finish_reason, call_field in (
            ("tool_calls", {}),
            ("function_call", {
                "function_call": {"name": "docs_find", "arguments": '{"query":"onboarding"}'},
            }),
            # An explicit legacy invocation is not a text-only assessment,
            # even if a provider incorrectly labels the choice as "stop".
            ("stop", {
                "function_call": {"name": "docs_find", "arguments": '{"query":"onboarding"}'},
            }),
        ):
            with self.subTest(finish_reason=finish_reason):
                self.client.post_json.reset_mock()
                self.client.post_json.return_value["choices"] = [{
                    "message": {"content": ASSESSMENT, **call_field},
                    "finish_reason": finish_reason,
                }]

                rc, out, err = self.run_probe("--mcp", "docs")

                self.client.post_json.assert_called_once()
                self.mcp_invoke.assert_not_called()
                self.assertNotEqual(rc, 0)
                self.assertEqual(out, "")
                self.assertIn("complete text answer", err)

    def test_rejects_truncated_filtered_blank_or_missing_assessment(self):
        for choices in (
            [{"message": {"content": ASSESSMENT}, "finish_reason": "length"}],
            [{"message": {"content": ASSESSMENT}, "finish_reason": "content_filter"}],
            [{"message": {"content": "   "}, "finish_reason": "stop"}],
            [{"message": {"content": {"docs": "yes"}}, "finish_reason": "stop"}],
            [],
        ):
            with self.subTest(choices=choices):
                self.client.post_json.reset_mock()
                self.client.post_json.return_value = {"choices": choices}

                rc, out, err = self.run_probe("--no-mcp")

                self.client.post_json.assert_called_once()
                self.assertNotEqual(rc, 0)
                self.assertEqual(out, "")
                self.assertIn("complete text answer", err)

    def test_nonfinal_or_nonassistant_provider_choice_is_not_a_completed_assessment(self):
        # Even syntactically valid assessment text cannot certify a completed
        # model turn if the provider marks the choice unfinished or gives it a
        # non-assistant role.
        for role, finish_reason, complete in (
            ("assistant", "stop", True),
            ("assistant", None, False),
            ("user", "stop", False),
        ):
            with self.subTest(role=role, finish_reason=finish_reason):
                self.client.post_json.reset_mock()
                self.client.post_json.return_value["choices"] = [{
                    "index": 0,
                    "message": {"role": role, "content": ASSESSMENT},
                    "finish_reason": finish_reason,
                }]

                rc, out, err = self.run_probe("--no-mcp")

                self.client.post_json.assert_called_once()
                self.assertEqual(self.client.post_json.call_args.args[1]["tool_choice"], "none")
                self.mcp_invoke.assert_not_called()
                if complete:
                    self.assertEqual(rc, 0, err)
                    self.assertEqual(json.loads(out)["final"], ASSESSMENT)
                else:
                    self.assertNotEqual(rc, 0, "incomplete or non-model turn cannot certify tool fit")
                    self.assertEqual(out, "")
                    self.assertTrue(err)

    def test_assessment_echoing_fake_client_key_is_redacted_without_breaking_json(self):
        fake_key = self.client.api_key
        self.client.post_json.return_value["choices"][0]["message"]["content"] = json.dumps({
            "docs": {
                "can_do": "limp",
                "missing_tools": [],
                "time_savers": [{
                    "key": "document-preview",
                    "summary": f"Preview documents without exposing {fake_key}.",
                }],
            },
        })

        rc, out, err = self.run_probe("--no-mcp")

        self.assertEqual(rc, 0, err)
        self.client.post_json.assert_called_once()
        self.assertNotIn(fake_key, out)
        self.assertNotIn(fake_key, err)
        answer = json.loads(json.loads(out)["final"])["docs"]
        self.assertEqual(answer["can_do"], "limp")
        self.assertEqual(answer["time_savers"], [{
            "key": "document-preview",
            "summary": "Preview documents without exposing [REDACTED].",
        }])

    def test_invalid_token_usage_leaves_the_assessment_and_spend_bound_available(self):
        for usage in (
            {"prompt_tokens": 41},
            {"prompt_tokens": 41, "completion_tokens": -1},
            {"prompt_tokens": True, "completion_tokens": 23},
        ):
            with self.subTest(usage=usage):
                self.client.post_json.reset_mock()
                self.client.post_json.return_value["usage"] = usage

                rc, out, err = self.run_probe("--no-mcp")

                self.assertEqual(rc, 0, err)
                self.client.post_json.assert_called_once()
                reply = json.loads(out)
                self.assertEqual(reply["final"], ASSESSMENT)
                self.assertEqual(reply["cost_upper_bound_usd"], 0.008448)
                self.assertIsNone(reply["usage"])

    def test_single_assessment_reports_one_completed_turn_without_tool_usage(self):
        rc, out, err = self.run_probe("--mcp", "docs")

        self.assertEqual(rc, 0, err)
        self.client.post_json.assert_called_once()
        self.mcp_invoke.assert_not_called()
        reply = json.loads(out)
        self.assertEqual(reply["final"], ASSESSMENT)
        usage = reply["usage"]
        self.assertAlmostEqual(usage["billed_total"], 0.000087)
        self.assertEqual(usage["api_calls_total"], 1)
        call, = usage["api_calls"]
        self.assertEqual(call["prompt_tokens"], 41)
        self.assertEqual(call["completion_tokens"], 23)
        self.assertEqual(usage["tools"], {})
        self.assertEqual(usage["buckets"], {})
        # The public ledger counts finished user turns separately from API
        # calls. A completed one-shot assessment is one turn, not zero.
        self.assertEqual(usage["turns"], 1)

    def test_rejects_model_without_function_calling_without_spending(self):
        self.capabilities["supportsFunctionCalling"] = False

        rc, out, err = self.run_probe("--no-mcp")

        self.client.post_json.assert_not_called()
        self.assertNotEqual(rc, 0)
        self.assertEqual(out, "")
        self.assertIn("function calling", err)

    def test_missing_sdk_stops_before_authentication_or_mcp_attachment(self):
        with mock.patch.object(chat._openai, "import_openai", return_value=None):
            rc, out, _ = self.run_probe("--mcp", "docs")

        self.assertNotEqual(rc, 0)
        self.assertEqual(out, "")
        self.build_client.assert_not_called()
        self.client.get_json.assert_not_called()
        self.attach.assert_not_called()
        self.client.post_json.assert_not_called()

    def test_rejects_interactive_mode_and_empty_input_before_spending(self):
        for options, prompt in [(("--interactive",), "Assess tools."), ((), "  ")]:
            with self.subTest(options=options):
                rc, out, err = self.run_probe(*options, prompt=prompt)

                self.client.post_json.assert_not_called()
                self.assertNotEqual(rc, 0)
                self.assertEqual(out, "")
                self.assertIn("one-shot message", err)

    def test_rejects_saved_session_modes_without_spending_or_saving(self):
        # A tool-fit assessment is one-shot, not a conversation continuation.
        # A saved transcript must never become additional paid probe context.
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as workspace:
            transcript = Path(workspace) / "transcript.json"
            messages = [{"role": "user", "content": "Previous unrelated task."}]
            transcript.write_text(json.dumps(messages), encoding="utf-8")
            original = transcript.read_bytes()
            session = chat._session.new_session("chat", messages=messages)

            with mock.patch.object(chat._session, "most_recent", return_value=session), \
                    mock.patch.object(chat._session, "save") as save:
                for options in (("--resume", str(transcript)), ("--continue",)):
                    with self.subTest(options=options):
                        rc, out, err = self.run_probe(*options)

                        self.assertNotEqual(rc, 0)
                        self.assertEqual(out, "")
                        self.assertIn("one-shot message", err)
                        self.build_client.assert_not_called()
                        self.attach.assert_not_called()
                        self.client.post_json.assert_not_called()
                        save.assert_not_called()
                        self.assertEqual(transcript.read_bytes(), original)

    def test_rejects_blank_positional_message_before_authentication(self):
        rc, out, err = self.run_probe("--no-mcp", message=" \t ")

        self.build_client.assert_not_called()
        self.client.post_json.assert_not_called()
        self.assertNotEqual(rc, 0)
        self.assertEqual(out, "")
        self.assertIn("one-shot message", err)

    def test_real_client_does_not_retry_failed_paid_probe(self):
        # Exercise VeniceClient's actual request path, not a post_json mock:
        # a retry after a timeout or provider error could incur another charge.
        client = VeniceClient("test-fake-key", base_url="https://venice.example.test")
        catalog = self.client.get_json.return_value
        self.build_client.return_value = client
        model_url = "https://venice.example.test/models?type=text"
        completion_url = "https://venice.example.test/chat/completions"

        for failure, expected_rc, error_text in (
            (429, 4, "429"),
            (503, 5, "503"),
            ("timeout", 8, "timed out"),
        ):
            with self.subTest(failure=failure):
                def urlopen(request, **kwargs):
                    if request.get_method() == "GET" and request.full_url == model_url:
                        response = mock.MagicMock()
                        response.__enter__.return_value = response
                        response.status = 200
                        response.headers = {"Content-Type": "application/json"}
                        response.read.return_value = json.dumps(catalog).encode("utf-8")
                        return response
                    self.assertEqual(request.get_method(), "POST")
                    self.assertEqual(request.full_url, completion_url)
                    body = json.loads(request.data)
                    self.assertEqual(body["tool_choice"], "none")
                    self.assertEqual(body["max_tokens"], 128)
                    if failure == "timeout":
                        raise TimeoutError("simulated timeout")
                    raise HTTPError(completion_url, failure, "Unavailable",
                                    {"Content-Type": "application/json", "Retry-After": "0"},
                                    io.BytesIO(b'{"error":"Unavailable"}'))

                with mock.patch("urllib.request.urlopen", side_effect=urlopen) as transport:
                    rc, out, err = self.run_probe("--no-mcp")

                self.assertEqual(rc, expected_rc, err)
                self.assertEqual(out, "")
                self.assertIn(error_text, err)
                self.assertEqual(
                    [(call.args[0].get_method(), call.args[0].full_url)
                     for call in transport.call_args_list],
                    [("GET", model_url), ("POST", completion_url)],
                )
                self.attach.assert_not_called()
                self.mcp_invoke.assert_not_called()

    def test_provider_error_closes_mcp_and_does_not_retry_the_completion(self):
        connection = mock.Mock()

        @contextlib.contextmanager
        def attach():
            connection.open()
            try:
                yield [self.mcp_tool]
            finally:
                connection.close()

        def fail_completion(*args):
            connection.open.assert_called_once()
            connection.close.assert_not_called()
            raise VeniceAPIError(
                500, "https://venice.example.test/chat/completions", "Unavailable",
            )

        self.attach.return_value = attach()
        self.client.post_json.side_effect = fail_completion

        rc, out, err = self.run_probe("--mcp", "docs")

        self.client.post_json.assert_called_once()
        self.mcp_invoke.assert_not_called()
        self.assertEqual(connection.mock_calls, [mock.call.open(), mock.call.close()])
        self.assertNotEqual(rc, 0)
        self.assertEqual(out, "")
        self.assertIn("500", err)
