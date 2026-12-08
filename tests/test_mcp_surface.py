"""Offline exact-surface contract for the three MCP server profiles (#256)."""
import asyncio
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock


ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = ROOT / "contracts" / "openapi" / "mcp-surface.json"
_HAS_MCP = importlib.util.find_spec("mcp") is not None


@unittest.skipUnless(_HAS_MCP, "mcp SDK not installed (expected on Python 3.9)")
class LiveMcpInventory(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location(
            "venice_mcp_surface", ROOT / "scripts" / "mcp_surface.py"
        )
        cls.inventory_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.inventory_module)

    def test_inventory_equals_committed_snapshot(self):
        # A real local MCP list_tools session, not function docstrings or schemas
        # reconstructed from the registration code. No Venice requests are needed.
        with mock.patch("venice.client.urllib.request.urlopen", side_effect=AssertionError("unexpected API call")):
            actual = asyncio.run(self.inventory_module.inventory())
        self.assertEqual(actual, json.loads(SNAPSHOT.read_text(encoding="utf-8")))

    def test_inventory_preserves_whitespace_only_drift(self):
        # Deliberately change the stored registered text, after production
        # normalization. The public MCP listing must expose it unchanged.
        build_server = self.inventory_module.build_server

        def changed_server(*args, **kwargs):
            server = build_server(*args, **kwargs)
            tool = server._tool_manager.get_tool("venice_chat")
            tool.description += "\n"
            return server

        with mock.patch.object(self.inventory_module, "build_server", side_effect=changed_server):
            changed = asyncio.run(self.inventory_module.inventory())
        expected = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
        self.assertNotEqual(changed, expected)
        expected["stdio"]["venice_chat"]["description"] += "\n"
        self.assertEqual(changed, expected)

    def test_generator_writes_committed_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "mcp-surface.json"
            with mock.patch("sys.argv", ["mcp_surface.py", str(output)]):
                self.inventory_module.main()
            self.assertEqual(output.read_bytes(), SNAPSHOT.read_bytes())
