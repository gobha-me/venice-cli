"""Real MCP description registration and served-text contracts (#275)."""
import asyncio
import importlib.util
import inspect
import json
import unittest
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_HAS_MCP = importlib.util.find_spec("mcp") is not None


@unittest.skipUnless(_HAS_MCP, "mcp SDK not installed (expected on Python 3.9)")
class TestMcpDescriptionNormalization(unittest.TestCase):
    def test_registration_normalizes_explicit_override_and_docstring_fallback(self):
        from mcp import Client
        from mcp.server.mcpserver import MCPServer

        from venice.mcp_server import _tool

        server = MCPServer("description-fixture")

        @_tool(server, name="explicit_fixture", title="Fixture title",
               description="\n    Explicit first line.\n        Nested detail.\n    ")
        def explicit(text: str) -> str:
            """A different function docstring that must not win."""
            return text

        @_tool(server, name="fallback_fixture")
        def fallback(text: str) -> str:
            """Fallback first line.

            Fallback second line.
            """
            return text

        async def listed():
            async with Client(server) as cli:
                return {tool.name: tool for tool in (await cli.list_tools()).tools}

        tools = asyncio.run(listed())
        self.assertEqual(set(tools), {"explicit_fixture", "fallback_fixture"})
        self.assertEqual(tools["explicit_fixture"].description, "Explicit first line.\n    Nested detail.")
        self.assertEqual(tools["explicit_fixture"].title, "Fixture title")
        self.assertEqual(tools["fallback_fixture"].description, "Fallback first line.\n\nFallback second line.")
        for name, tool in tools.items():
            with self.subTest(tool=name):
                self.assertEqual(tool.input_schema["required"], ["text"])
                self.assertEqual(tool.input_schema["properties"]["text"]["type"], "string")

    def test_all_profiles_serve_nonempty_exact_normalized_descriptions_and_schemas(self):
        spec = importlib.util.spec_from_file_location(
            "venice_description_inventory", _ROOT / "scripts" / "mcp_surface.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        actual = asyncio.run(module.inventory())
        expected = json.loads((_ROOT / "contracts" / "openapi" / "mcp-surface.json").read_text(encoding="utf-8"))
        self.assertEqual(set(actual), {"stdio", "http_minimal", "http_media"})
        self.assertEqual(set(actual), set(expected))
        for profile, tools in actual.items():
            self.assertEqual(set(tools), set(expected[profile]))
            for name, tool in tools.items():
                with self.subTest(profile=profile, tool=name):
                    description = tool["description"]
                    self.assertTrue(description.strip())
                    self.assertEqual(description, inspect.cleandoc(description))
                    self.assertEqual(description, expected[profile][name]["description"])
                    self.assertEqual(tool["input_schema"], expected[profile][name]["input_schema"])
