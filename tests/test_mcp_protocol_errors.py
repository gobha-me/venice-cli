"""Negative MCP protocol tests against the real server and loopback fake API (#263)."""
import asyncio
import contextlib
import importlib.util
import json
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path

from tests._venice_fake_server import FakeVenice
from venice.client import VeniceClient

_HAS_MCP = importlib.util.find_spec("mcp") is not None
_HAS_OPENAI = importlib.util.find_spec("openai") is not None
_ROOT = Path(__file__).resolve().parents[1]
_FAKE_KEY = "test-fake-key"


@unittest.skipUnless(_HAS_MCP, "mcp SDK not installed (expected on Python 3.9)")
class TestMcpProtocolErrors(unittest.TestCase):
    def assert_clean_payload(self, payload):
        self.assertNotIn("Traceback (most recent call last)", payload)
        self.assertNotIn(_FAKE_KEY, payload)

    @contextlib.asynccontextmanager
    async def stdio(self, api, directory):
        env = dict(os.environ, HOME=directory, XDG_CONFIG_HOME=directory,
                   VENICE_API_KEY=_FAKE_KEY, VENICE_BASE_URL=api.base_url,
                   PYTHONPATH=str(_ROOT / "src"))
        proc = await asyncio.create_subprocess_exec(
            sys.executable, "-m", "venice", "mcp-serve", env=env, cwd=directory,
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stderr = asyncio.create_task(proc.stderr.read())
        try:
            yield proc
        finally:
            if proc.returncode is None:
                proc.stdin.close()
                try:
                    await asyncio.wait_for(proc.wait(), 10)
                except asyncio.TimeoutError:
                    proc.kill()
                    await proc.wait()
                    self.fail("MCP child did not exit after stdin closed")
            self.assertEqual(proc.returncode, 0)
            self.assert_clean_payload((await stderr).decode("utf-8"))

    async def send(self, proc, message):
        wire = json.dumps(message) if isinstance(message, dict) else message
        proc.stdin.write(wire.encode("utf-8") + b"\n")
        await proc.stdin.drain()

    async def receive(self, proc):
        line = await asyncio.wait_for(proc.stdout.readline(), 10)
        self.assertTrue(line, "MCP server closed before replying")
        decoded = line.decode("utf-8")
        self.assert_clean_payload(decoded)
        return json.loads(decoded)

    async def initialize(self, proc):
        await self.send(proc, {"jsonrpc": "2.0", "id": 1, "method": "initialize",
                               "params": {"protocolVersion": "2025-11-25", "capabilities": {},
                                          "clientInfo": {"name": "fixture", "version": "1"}}})
        response = await self.receive(proc)
        self.assertEqual(response["id"], 1)
        self.assertEqual(response["result"]["serverInfo"]["name"], "venice")
        await self.send(proc, {"jsonrpc": "2.0", "method": "notifications/initialized"})

    def test_bad_frame_is_discarded_unknown_method_is_reported_and_ping_survives(self):
        async def exercise(api, root):
            async with self.stdio(api, root) as proc:
                await self.initialize(proc)
                # A malformed JSON line cannot carry an id; the stdio SDK drops it.
                await self.send(proc, "{")
                await self.send(proc, {"jsonrpc": "2.0", "id": 2, "method": "fixture/unknown"})
                self.assertEqual(await self.receive(proc), {
                    "jsonrpc": "2.0", "id": 2,
                    "error": {"code": -32601, "message": "Method not found", "data": "fixture/unknown"},
                })
                await self.send(proc, {"jsonrpc": "2.0", "id": 3, "method": "ping"})
                self.assertEqual(await self.receive(proc), {"jsonrpc": "2.0", "id": 3, "result": {}})
                proc.stdin.close()
                self.assertEqual(await asyncio.wait_for(proc.stdout.read(), 10), b"")

        with FakeVenice() as api, tempfile.TemporaryDirectory() as root:
            asyncio.run(exercise(api, root))
            self.assertEqual(api.paths, [])

    def test_unknown_tool_invalid_arguments_and_prompt_limit_do_not_call_api(self):
        from mcp import Client

        from venice.mcp_server import build_server

        async def exercise(api, root):
            server = build_server(VeniceClient(_FAKE_KEY, base_url=api.base_url), doc={}, root=root)
            async with Client(server) as cli:
                unknown = await cli.call_tool("fixture-unknown", {})
                self.assertTrue(unknown.is_error)
                self.assertEqual(len(unknown.content), 1)
                self.assertEqual(unknown.content[0].text, "Unknown tool: fixture-unknown")
                self.assert_clean_payload(unknown.content[0].text)
                for args, expected in (({}, "Field required"),
                                       ({"message": 123}, "Input should be a valid string")):
                    with self.subTest(args=args):
                        result = await cli.call_tool("venice_chat", args)
                        self.assertTrue(result.is_error)
                        self.assertEqual(len(result.content), 1)
                        text = result.content[0].text
                        self.assertTrue(text.startswith("Error executing tool venice_chat: 1 validation error"))
                        self.assertIn(expected, text)
                        self.assert_clean_payload(text)
                result = await cli.call_tool("venice_video", {"prompt": "x" * 32001})
                self.assertFalse(result.is_error)  # domain error uses the stable JSON envelope
                text = result.content[0].text
                self.assertEqual(json.loads(text), {"status": "error", "message": "video: prompt exceeds 32000 chars"})
                self.assert_clean_payload(text)
                listed = await cli.list_tools()
                self.assertIn("venice_chat", {tool.name for tool in listed.tools})

        with FakeVenice() as api, tempfile.TemporaryDirectory() as root:
            asyncio.run(exercise(api, root))
            self.assertEqual(api.paths, [])

    def test_upstream_api_exception_has_exact_tool_error_and_no_file(self):
        from mcp import Client

        from venice.mcp_server import build_server

        async def exercise(api, root):
            server = build_server(VeniceClient(_FAKE_KEY, base_url=api.base_url), doc={}, root=root)
            async with Client(server) as cli:
                result = await cli.call_tool("venice_tts", {"text": "fixture", "confirm": True,
                                                           "output_dir": root})
                self.assertFalse(result.is_error)  # API exceptions use the domain error envelope
                self.assertEqual(len(result.content), 1)
                text = result.content[0].text
                self.assertEqual(json.loads(text), {"status": "error", "message": (
                    f"tts failed: HTTP 404 from {api.base_url}/audio/speech [NOT_FOUND]\n"
                    '  body: {"error": {"code": "NOT_FOUND", "message": "/audio/speech"}}'
                )})
                self.assert_clean_payload(text)
                self.assertIn("venice_tts", {tool.name for tool in (await cli.list_tools()).tools})

        with FakeVenice() as api, tempfile.TemporaryDirectory() as root:
            api.set_models("tts", [{"id": "tts-kokoro", "model_spec": {
                "pricing": {"input": {"usd": 3.5}}, "supported_formats": ["mp3"],
                "default_format": "mp3",
            }}])
            # FakeVenice deliberately rejects unimplemented routes with a 404.
            asyncio.run(exercise(api, root))
            self.assertEqual(api.paths, ["/models", "/audio/speech"])
            self.assertEqual(list(Path(root).iterdir()), [])

    @unittest.skipUnless(_HAS_OPENAI, "OpenAI extra required for chat tool")
    def test_stdin_close_during_an_inflight_tool_leaves_no_traceback(self):
        async def exercise(api, root):
            loop = asyncio.get_running_loop()
            entered = asyncio.Event()
            release = threading.Event()
            original = api._next_chat

            def paused_reply():
                loop.call_soon_threadsafe(entered.set)
                release.wait(10)
                return original()

            # Block only the fake API transport, not the server or its tool.
            api._next_chat = paused_reply
            try:
                async with self.stdio(api, root) as proc:
                    await self.initialize(proc)
                    await self.send(proc, {"jsonrpc": "2.0", "id": 2, "method": "tools/call",
                                           "params": {"name": "venice_chat", "arguments": {"message": "fixture"}}})
                    await asyncio.wait_for(entered.wait(), 10)
                    self.assertIn("/chat/completions", api.paths)
                    proc.stdin.close()
                    await asyncio.wait_for(proc.stdin.wait_closed(), 10)
                    release.set()
                    remainder = await asyncio.wait_for(proc.stdout.read(), 10)
                    self.assert_clean_payload(remainder.decode("utf-8"))
                    for line in remainder.splitlines():
                        self.assertEqual(json.loads(line)["jsonrpc"], "2.0")
                    await asyncio.wait_for(proc.wait(), 10)
            finally:
                release.set()

        with FakeVenice() as api, tempfile.TemporaryDirectory() as root:
            api.reply("completed fixture reply")
            asyncio.run(exercise(api, root))
            self.assertEqual(api.paths, ["/models", "/chat/completions"])
