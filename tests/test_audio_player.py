"""Local player discovery and failure contracts with real PATH stubs (#264)."""
import contextlib
import errno
import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from venice import audio_player


@unittest.skipUnless(os.name == "posix", "requires POSIX executable bits and /bin/sh")
class TestAudioPlayer(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.players = self.root / "players"
        self.players.mkdir()
        self.capture = self.root / "invocation.txt"
        self.audio = self.root / "a clip with spaces.wav"
        self.audio.write_bytes(b"fixture audio")
        env = mock.patch.dict(os.environ, {
            "PATH": str(self.players), "AUDIO_PLAYER_CAPTURE": str(self.capture),
            "HOME": str(self.root), "VENICE_API_KEY": "test-fake-key",
        })
        env.start()
        self.addCleanup(env.stop)

    def stub(self, name, *, exit_code=0, executable=True, interpreter="/bin/sh"):
        path = self.players / name
        path.write_text(
            f"#!{interpreter}\n"
            "printf '%s\\n' \"$@\" > \"$AUDIO_PLAYER_CAPTURE\"\n"
            f"exit {exit_code}\n",
            encoding="utf-8",
        )
        path.chmod(0o700 if executable else 0o600)
        return path

    def play(self):
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            result = audio_player.play(self.audio)
        self.assertIs(type(result), bool)
        return result, err.getvalue()

    def no_player_message(self):
        return (
            "no audio player found (tried paplay/aplay/ffplay/mpg123/play/afplay)\n"
            f"saved to {self.audio}; play manually with your preferred tool.\n"
        )

    def test_empty_path_has_no_player_and_returns_false_with_hint(self):
        self.assertIsNone(audio_player.find_player())
        self.assertIs(audio_player.has_player(), False)
        self.assertEqual(self.play(), (False, self.no_player_message()))
        self.assertFalse(self.capture.exists())
        self.assertEqual(self.audio.read_bytes(), b"fixture audio")

    def test_first_candidate_missing_selects_second_before_later_candidate(self):
        self.stub("aplay")
        self.stub("ffplay")
        name, builder = audio_player.find_player()
        self.assertEqual(name, "aplay")
        self.assertEqual(builder(self.audio), ["aplay", "-q", str(self.audio)])
        self.assertIs(audio_player.has_player(), True)
        self.assertEqual(self.play(), (True, ""))
        self.assertEqual(self.capture.read_text().splitlines(), ["-q", str(self.audio)])

    def test_nonexecutable_player_is_ignored_then_fallback_is_used(self):
        self.stub("paplay", executable=False)
        self.assertIsNone(audio_player.find_player())
        self.assertIs(audio_player.has_player(), False)
        self.assertEqual(self.play(), (False, self.no_player_message()))
        self.assertFalse(self.capture.exists())
        self.stub("aplay")
        self.assertEqual(audio_player.find_player()[0], "aplay")
        self.assertEqual(self.play(), (True, ""))
        self.assertEqual(self.capture.read_text().splitlines(), ["-q", str(self.audio)])

    def test_nonzero_player_exit_returns_false_without_trying_second_player(self):
        self.stub("paplay", exit_code=17)
        self.stub("aplay")
        self.assertEqual(audio_player.find_player()[0], "paplay")
        self.assertEqual(self.play(), (False, f"paplay exited 17; saved to {self.audio}\n"))
        self.assertEqual(self.capture.read_text().splitlines(), [str(self.audio)])
        self.assertEqual(self.audio.read_bytes(), b"fixture audio")

    def test_all_player_builders_preserve_space_containing_path_as_one_argument(self):
        for name, flags in (
            ("paplay", []), ("aplay", ["-q"]),
            ("ffplay", ["-nodisp", "-autoexit", "-loglevel", "quiet"]),
            ("mpg123", ["-q"]), ("play", ["-q"]), ("afplay", []),
        ):
            with self.subTest(player=name):
                executable = self.stub(name)
                try:
                    found, builder = audio_player.find_player()
                    self.assertEqual(found, name)
                    self.assertEqual(builder(self.audio), [name, *flags, str(self.audio)])
                    self.assertEqual(self.play(), (True, ""))
                    self.assertEqual(self.capture.read_text().splitlines(), [*flags, str(self.audio)])
                finally:
                    executable.unlink()

    def test_executable_with_unavailable_interpreter_returns_false(self):
        self.stub("paplay", interpreter=str(self.root / "missing-interpreter"))
        self.assertIs(audio_player.has_player(), True)
        error = FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), "paplay")
        self.assertEqual(self.play(), (False, f"playback aborted ({error}); file is at {self.audio}\n"))
        self.assertFalse(self.capture.exists())
