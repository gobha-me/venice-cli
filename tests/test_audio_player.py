"""Exercise audio playback through real temporary executables (issue #264)."""

from __future__ import annotations

import contextlib
import errno
import io
import json
import os
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tests._drive import build_env
from tests._venice_fake_server import WAV_BYTES, FakeVenice
from venice import audio_player

# README's documented precedence, independent of the implementation's table.
PLAYERS = ("paplay", "aplay", "ffplay", "mpg123", "play", "afplay")


def _python_launcher(script):
    # A shebang splits interpreter paths at spaces. The shell preserves both
    # the interpreter and the Python program as single quoted arguments.
    return (
        f'#!/bin/sh\nexec {shlex.quote(sys.executable)} -c {shlex.quote(script)} "$@"\n'
    )


class AudioPlayerBoundaryTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="audio player ")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.bin = self.root / "player tools"
        self.bin.mkdir()
        self.record = self.root / "invocation.json"
        self.audio = self.root / "sound with spaces.wav"
        self.audio.write_bytes(b"RIFF\x00\x00\x00\x00WAVE")
        # PATH is the executable-discovery boundary. Never replace the player
        # module, shutil.which, or subprocess.run with a test double.
        environment = patch.dict(os.environ, {"PATH": str(self.bin)})
        environment.start()
        self.addCleanup(environment.stop)

    def install_player(self, name, *, status=0, executable=True, trace=None):
        path = self.bin / name
        trace_call = ""
        if trace is not None:
            trace_call = (
                f"with Path({str(trace)!r}).open('a', encoding='utf-8') as calls:\n"
                f"    print({name!r}, file=calls)\n"
            )
        path.write_text(
            _python_launcher(
                "import json\n"
                "from pathlib import Path\n"
                "import sys\n"
                f"{trace_call}"
                f"Path({str(self.record)!r}).write_text("
                f"json.dumps({{'player': {name!r}, 'argv': sys.argv[1:]}}))\n"
                f"raise SystemExit({status!r})\n"
            ),
            encoding="utf-8",
        )
        path.chmod(0o755 if executable else 0o644)
        return path

    def recorded_call(self):
        return json.loads(self.record.read_text(encoding="utf-8"))

    def play_from_temp_directory(self, audio, *, search_path=None):
        probe = (
            "import sys\n"
            "from pathlib import Path\n"
            "from venice import audio_player\n"
            "print(repr(audio_player.play(Path(sys.argv[1]))))\n"
        )
        import_root = Path(audio_player.__file__).resolve().parents[1]
        if search_path is None:
            search_path = str(self.bin.relative_to(self.root))
        return subprocess.run(
            [sys.executable, "-c", probe, str(audio)],
            cwd=self.root,
            env={
                **os.environ,
                "PATH": search_path,
                "PYTHONPATH": str(import_root),
                "PYTHONUTF8": "1",
                "PYTHONIOENCODING": "utf-8",
            },
            capture_output=True,
            encoding="utf-8",
            check=True,
            timeout=10,
        )

    def test_empty_path_has_no_player_and_play_returns_false(self):
        self.assertIsNone(audio_player.find_player())
        self.assertIs(audio_player.has_player(), False)
        errors, output = io.StringIO(), io.StringIO()
        with contextlib.redirect_stderr(errors), contextlib.redirect_stdout(output):
            self.assertIs(audio_player.play(self.audio), False)
        self.assertEqual(
            errors.getvalue(),
            "no audio player found (tried " + "/".join(PLAYERS) + ")\n"
            f"saved to {self.audio}; play manually with your preferred tool.\n",
        )
        self.assertEqual(output.getvalue(), "")

    def test_first_available_player_wins_over_all_later_candidates(self):
        for name in PLAYERS:
            self.install_player(name)
        self.assertIs(audio_player.has_player(), True)
        self.assertIs(audio_player.play(self.audio), True)
        self.assertEqual(self.recorded_call()["player"], "paplay")

    def test_missing_first_candidate_selects_second(self):
        self.install_player("aplay")
        self.install_player("ffplay")
        self.assertIs(audio_player.has_player(), True)
        self.assertIs(audio_player.play(self.audio), True)
        self.assertEqual(self.recorded_call()["player"], "aplay")

    def test_discovery_does_not_launch_player_and_play_launches_once(self):
        calls = self.root / "paplay invocations"
        player = self.bin / "paplay"
        player.write_text(
            f"#!/bin/sh\nprintf '%s\\n' \"$@\" >> {shlex.quote(str(calls))}\n",
            encoding="utf-8",
        )
        player.chmod(0o755)

        selected, _ = audio_player.find_player()
        self.assertEqual(selected, "paplay")
        self.assertIs(audio_player.has_player(), True)
        self.assertFalse(calls.exists())

        self.assertIs(audio_player.play(self.audio), True)
        self.assertEqual(calls.read_text(encoding="utf-8"), f"{self.audio}\n")

    def test_player_priority_with_all_lower_priority_candidates_present(self):
        launches = self.root / "player launches"
        installed = [
            (name, self.install_player(name, trace=launches)) for name in PLAYERS
        ]
        for name, path in installed:
            with self.subTest(player=name):
                launches.unlink(missing_ok=True)
                selected, _ = audio_player.find_player()
                self.assertEqual(selected, name)
                self.assertIs(audio_player.has_player(), True)
                self.assertIs(audio_player.play(self.audio), True)
                self.assertEqual(launches.read_text(encoding="utf-8"), f"{name}\n")
                call = self.recorded_call()
                self.assertEqual(call["player"], name)
                self.assertEqual(call["argv"][-1], str(self.audio))
                self.assertEqual(call["argv"].count(str(self.audio)), 1)
            path.unlink()

    def test_non_executable_first_candidate_falls_back_to_second(self):
        self.install_player("paplay", executable=False)
        self.install_player("aplay")
        self.assertIs(audio_player.play(self.audio), True)
        self.assertEqual(self.recorded_call()["player"], "aplay")

    def test_successful_fallback_launches_only_the_first_available_player(self):
        self.install_player("paplay", executable=False)
        for name in ("aplay", "ffplay", "mpg123"):
            player = self.bin / name
            player.write_text(
                f"#!/bin/sh\nprintf '%s\\n' {name} \"$@\" >> "
                f"{shlex.quote(str(self.record))}\n",
                encoding="utf-8",
            )
            player.chmod(0o755)

        with contextlib.redirect_stderr(io.StringIO()) as errors:
            self.assertIs(audio_player.play(self.audio), True)

        self.assertEqual(errors.getvalue(), "")
        self.assertEqual(
            self.record.read_text(encoding="utf-8"), f"aplay\n-q\n{self.audio}\n"
        )

    def test_preferred_player_takes_over_after_it_becomes_executable(self):
        preferred = self.install_player("paplay", executable=False)
        self.install_player("aplay", status=17)
        errors = io.StringIO()

        with contextlib.redirect_stderr(errors):
            self.assertIs(audio_player.play(self.audio), False)

        self.assertEqual(errors.getvalue(), f"aplay exited 17; saved to {self.audio}\n")
        self.assertEqual(
            self.recorded_call(), {"player": "aplay", "argv": ["-q", str(self.audio)]}
        )

        self.record.unlink()
        preferred.chmod(0o755)

        self.assertIs(audio_player.play(self.audio), True)
        self.assertEqual(
            self.recorded_call(), {"player": "paplay", "argv": [str(self.audio)]}
        )

    def test_directory_named_like_player_is_not_selected(self):
        (self.bin / "paplay").mkdir(mode=0o755)
        self.install_player("aplay")
        self.install_player("ffplay")

        selected, _ = audio_player.find_player()

        self.assertEqual(selected, "aplay")
        self.assertIs(audio_player.play(self.audio), True)
        self.assertEqual(self.recorded_call()["player"], "aplay")

    def test_named_pipe_with_execute_bits_is_skipped_for_fallback(self):
        pipe = self.bin / "paplay"
        os.mkfifo(pipe)
        pipe.chmod(0o755)
        self.install_player("aplay", status=47)

        with contextlib.redirect_stderr(io.StringIO()) as errors:
            self.assertIs(audio_player.play(self.audio), False)

        self.assertEqual(errors.getvalue(), f"aplay exited 47; saved to {self.audio}\n")
        self.assertEqual(
            self.recorded_call(), {"player": "aplay", "argv": ["-q", str(self.audio)]}
        )
        selected, _ = audio_player.find_player()
        self.assertEqual(selected, "aplay")

    def test_only_executable_named_pipe_reports_no_player(self):
        pipe = self.root / "paplay"
        os.mkfifo(pipe)
        pipe.chmod(0o755)
        search_path = os.pathsep.join((str(self.bin), ""))
        saved_audio = self.audio.read_bytes()

        result = self.play_from_temp_directory(self.audio, search_path=search_path)

        self.assertEqual(result.stdout, "False\n")
        self.assertEqual(
            result.stderr,
            f"no audio player found (tried {'/'.join(PLAYERS)})\n"
            f"saved to {self.audio}; play manually with your preferred tool.\n",
        )
        self.assertEqual(self.audio.read_bytes(), saved_audio)

    def test_executable_socket_is_not_an_available_player(self):
        # Bind by relative name so a long temporary directory fits sockaddr_un.
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(self.bin)

        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as endpoint:
            endpoint.bind("paplay")
            Path("paplay").chmod(0o755)

            self.assertIsNone(audio_player.find_player())
            self.assertIs(audio_player.has_player(), False)
            with contextlib.redirect_stderr(io.StringIO()) as errors:
                self.assertIs(audio_player.play(self.audio), False)

        self.assertEqual(
            errors.getvalue(),
            f"no audio player found (tried {'/'.join(PLAYERS)})\n"
            f"saved to {self.audio}; play manually with your preferred tool.\n",
        )

    def test_pipe_symlink_does_not_hide_executable_with_same_name_later_on_path(self):
        later = self.root / "more player tools"
        later.mkdir()
        self.install_player("paplay", status=53).rename(later / "paplay")

        pipe = self.bin / "pipe target"
        os.mkfifo(pipe)
        pipe.chmod(0o755)
        (self.bin / "paplay").symlink_to(pipe.name)

        fallback_record = self.root / "fallback invocation"
        fallback = self.bin / "aplay"
        fallback.write_text(
            f"#!/bin/sh\nprintf '%s\\n' \"$@\" > {shlex.quote(str(fallback_record))}\n",
            encoding="utf-8",
        )
        fallback.chmod(0o755)

        search_path = os.pathsep.join((str(self.bin), str(later)))
        with (
            patch.dict(os.environ, {"PATH": search_path}),
            contextlib.redirect_stderr(io.StringIO()) as errors,
        ):
            selected, _ = audio_player.find_player()
            self.assertEqual(selected, "paplay")
            self.assertIs(audio_player.play(self.audio), False)

        self.assertEqual(
            errors.getvalue(), f"paplay exited 53; saved to {self.audio}\n"
        )
        self.assertEqual(
            self.recorded_call(), {"player": "paplay", "argv": [str(self.audio)]}
        )
        self.assertFalse(fallback_record.exists())

    def test_executable_later_on_path_wins_over_lower_priority_player(self):
        later = self.root / "more player tools"
        later.mkdir()
        self.install_player("paplay").rename(later / "paplay")
        self.install_player("paplay", executable=False)
        self.install_player("aplay")
        search_path = os.pathsep.join((str(self.bin), str(later)))

        with patch.dict(os.environ, {"PATH": search_path}):
            self.assertIs(audio_player.play(self.audio), True)
        self.assertEqual(
            self.recorded_call(),
            {"player": "paplay", "argv": [str(self.audio)]},
        )

    def test_path_entry_with_trailing_space_selects_the_literal_directory(self):
        spaced_bin = self.bin.with_name(self.bin.name + " ")
        spaced_bin.mkdir()
        self.install_player("aplay", status=43).rename(spaced_bin / "aplay")
        self.install_player("paplay", executable=False).rename(spaced_bin / "paplay")
        unexpected_call = self.root / "trimmed path invocation"
        other_player = self.bin / "aplay"
        other_player.write_text(
            f"#!/bin/sh\n: > {shlex.quote(str(unexpected_call))}\n",
            encoding="utf-8",
        )
        other_player.chmod(0o755)

        search_path = os.pathsep.join((str(spaced_bin), str(self.bin)))
        with (
            patch.dict(os.environ, {"PATH": search_path}),
            contextlib.redirect_stderr(io.StringIO()) as errors,
        ):
            selected, _ = audio_player.find_player()
            self.assertEqual(selected, "aplay")
            self.assertIs(audio_player.play(self.audio), False)

        self.assertEqual(errors.getvalue(), f"aplay exited 43; saved to {self.audio}\n")
        self.assertEqual(
            self.recorded_call(), {"player": "aplay", "argv": ["-q", str(self.audio)]}
        )
        self.assertFalse(unexpected_call.exists())

    @unittest.skipUnless(sys.platform == "linux", "requires non-UTF-8 path support")
    def test_fallback_player_in_non_utf8_path_directory_reports_its_exit(self):
        raw_bin = self.root / os.fsdecode(b"more player tools \xff")
        raw_bin.mkdir()
        self.install_player("aplay", status=46).rename(raw_bin / "aplay")
        self.install_player("paplay", executable=False)
        self.install_player("ffplay")
        search_path = os.pathsep.join((str(self.bin), str(raw_bin)))

        with (
            patch.dict(os.environ, {"PATH": search_path}),
            contextlib.redirect_stderr(io.StringIO()) as errors,
        ):
            selected, _ = audio_player.find_player()
            self.assertEqual(selected, "aplay")
            self.assertIs(audio_player.play(self.audio), False)

        self.assertEqual(errors.getvalue(), f"aplay exited 46; saved to {self.audio}\n")
        self.assertEqual(
            self.recorded_call(), {"player": "aplay", "argv": ["-q", str(self.audio)]}
        )

    def test_path_entry_with_symlink_and_parent_selects_physical_player(self):
        physical_bin = self.root / "physical player tools"
        child = physical_bin / "child"
        child.mkdir(parents=True)
        (self.bin / "linked child").symlink_to(child, target_is_directory=True)
        self.install_player("ffplay", status=39).rename(physical_bin / "ffplay")
        self.install_player("aplay", executable=False)
        unexpected_call = self.root / "mpg123 invocation"
        fallback = self.bin / "mpg123"
        fallback.write_text(
            f"#!/bin/sh\n: > {shlex.quote(str(unexpected_call))}\n",
            encoding="utf-8",
        )
        fallback.chmod(0o755)
        linked_entry = self.bin / "linked child" / ".."
        search_path = os.pathsep.join((str(linked_entry), str(self.bin)))

        with (
            patch.dict(os.environ, {"PATH": search_path}),
            contextlib.redirect_stderr(io.StringIO()) as errors,
        ):
            selected, _ = audio_player.find_player()
            self.assertEqual(selected, "ffplay")
            self.assertIs(audio_player.play(self.audio), False)

        self.assertEqual(
            errors.getvalue(), f"ffplay exited 39; saved to {self.audio}\n"
        )
        self.assertEqual(
            self.recorded_call(),
            {
                "player": "ffplay",
                "argv": ["-nodisp", "-autoexit", "-loglevel", "quiet", str(self.audio)],
            },
        )
        self.assertFalse(unexpected_call.exists())

    def test_non_directory_path_entry_does_not_hide_player_failure(self):
        path_file = self.root / "not a directory"
        path_file.touch()
        self.install_player("afplay", status=42)
        search_path = os.pathsep.join((str(path_file), str(self.bin)))
        errors = io.StringIO()

        with (
            patch.dict(os.environ, {"PATH": search_path}),
            contextlib.redirect_stderr(errors),
        ):
            selected, _ = audio_player.find_player()
            self.assertEqual(selected, "afplay")
            self.assertIs(audio_player.play(self.audio), False)

        self.assertEqual(
            errors.getvalue(), f"afplay exited 42; saved to {self.audio}\n"
        )
        self.assertEqual(
            self.recorded_call(), {"player": "afplay", "argv": [str(self.audio)]}
        )

    def test_player_wrapper_can_find_its_helper_on_a_later_path_entry(self):
        helpers = self.root / "player helper tools"
        helpers.mkdir()
        helper = self.install_player("audio-decoder", status=42)
        helper.rename(helpers / helper.name)
        self.install_player("paplay", executable=False)
        fallback_launches = self.root / "fallback launches"
        self.install_player("ffplay", trace=fallback_launches)
        wrapper = self.bin / "aplay"
        wrapper.write_text('#!/bin/sh\nexec audio-decoder "$@"\n', encoding="utf-8")
        wrapper.chmod(0o755)
        search_path = os.pathsep.join((str(self.bin), str(helpers)))

        with (
            patch.dict(os.environ, {"PATH": search_path}),
            contextlib.redirect_stderr(io.StringIO()) as errors,
        ):
            self.assertIs(audio_player.play(self.audio), False)

        self.assertEqual(errors.getvalue(), f"aplay exited 42; saved to {self.audio}\n")
        self.assertEqual(
            self.recorded_call(),
            {"player": "audio-decoder", "argv": ["-q", str(self.audio)]},
        )
        self.assertFalse(fallback_launches.exists())

    def test_player_lookup_uses_directory_search_permission(self):
        unsearchable = self.root / "read only tools"
        unsearchable.mkdir()
        self.install_player("paplay").rename(unsearchable / "paplay")
        exit_code = 128 + signal.SIGTERM
        self.install_player("aplay", status=exit_code)

        self.addCleanup(unsearchable.chmod, 0o700)
        self.addCleanup(self.bin.chmod, 0o700)
        unsearchable.chmod(0o400)
        self.bin.chmod(0o100)
        if os.access(unsearchable, os.X_OK) or os.access(self.bin, os.R_OK):
            self.skipTest("test process can bypass directory permissions")

        search_path = os.pathsep.join((str(unsearchable), str(self.bin)))
        errors = io.StringIO()
        with (
            patch.dict(os.environ, {"PATH": search_path}),
            contextlib.redirect_stderr(errors),
        ):
            selected, _ = audio_player.find_player()
            self.assertEqual(selected, "aplay")
            self.assertIs(audio_player.play(self.audio), False)

        self.assertEqual(
            errors.getvalue(), f"aplay exited {exit_code}; saved to {self.audio}\n"
        )
        self.assertEqual(
            self.recorded_call(), {"player": "aplay", "argv": ["-q", str(self.audio)]}
        )

    def test_execute_only_regular_player_takes_precedence(self):
        # A native executable can run without read permission. paplay passes
        # the audio path directly, so the shell can use it as its test script.
        player = self.bin / "paplay"
        shutil.copyfile("/bin/sh", player)
        player.chmod(0o100)
        if os.access(player, os.R_OK):
            self.skipTest("test process can bypass file read permissions")

        self.audio.write_text("exit 54\n", encoding="utf-8")
        self.install_player("aplay")  # Only aplay can write the invocation record.

        selected, _ = audio_player.find_player()
        self.assertEqual(selected, "paplay")
        self.assertIs(audio_player.has_player(), True)
        with contextlib.redirect_stderr(io.StringIO()) as errors:
            self.assertIs(audio_player.play(self.audio), False)

        self.assertEqual(
            errors.getvalue(), f"paplay exited 54; saved to {self.audio}\n"
        )
        self.assertFalse(self.record.exists())

    def test_group_and_other_execute_bits_do_not_grant_owner_access(self):
        preferred = self.install_player("paplay")
        preferred.chmod(0o655)
        if os.access(preferred, os.X_OK):
            self.skipTest("test process can bypass owner execute permission")
        self.install_player("aplay", status=57)

        selected, _ = audio_player.find_player()
        self.assertEqual(selected, "aplay")
        with contextlib.redirect_stderr(io.StringIO()) as errors:
            self.assertIs(audio_player.play(self.audio), False)

        self.assertEqual(errors.getvalue(), f"aplay exited 57; saved to {self.audio}\n")
        self.assertEqual(
            self.recorded_call(), {"player": "aplay", "argv": ["-q", str(self.audio)]}
        )

    def test_overlong_path_component_does_not_hide_fallback_player(self):
        name_limit = os.pathconf(self.root, "PC_NAME_MAX")
        if name_limit <= 0:
            self.skipTest("temporary filesystem has no finite name limit")
        unusable = self.root / ("x" * (name_limit + 1))
        self.install_player("aplay", status=55)

        search_path = os.pathsep.join((str(unusable), str(self.bin)))
        with (
            patch.dict(os.environ, {"PATH": search_path}),
            contextlib.redirect_stderr(io.StringIO()) as errors,
        ):
            selected, _ = audio_player.find_player()
            self.assertEqual(selected, "aplay")
            self.assertIs(audio_player.play(self.audio), False)

        self.assertEqual(errors.getvalue(), f"aplay exited 55; saved to {self.audio}\n")
        self.assertEqual(
            self.recorded_call(), {"player": "aplay", "argv": ["-q", str(self.audio)]}
        )

    @unittest.skipUnless(
        sys.platform.startswith("linux"), "requires Linux execve limits"
    )
    def test_oversized_path_reports_launch_failure_and_recovers(self):
        self.install_player("aplay")
        # Linux limits each environment string passed to execve to 32 pages.
        oversized_entry = "x" * (32 * os.sysconf("SC_PAGE_SIZE"))
        search_path = os.pathsep.join((str(self.bin), oversized_entry))
        launch_error = OSError(errno.E2BIG, os.strerror(errno.E2BIG), "aplay")

        with (
            patch.dict(os.environ, {"PATH": search_path}),
            contextlib.redirect_stderr(io.StringIO()) as errors,
        ):
            selected, _ = audio_player.find_player()
            self.assertEqual(selected, "aplay")
            self.assertIs(audio_player.play(self.audio), False)

        self.assertEqual(
            errors.getvalue(),
            f"playback aborted ({launch_error}); file is at {self.audio}\n",
        )
        self.assertFalse(self.record.exists())

        self.assertIs(audio_player.play(self.audio), True)
        self.assertEqual(
            self.recorded_call(), {"player": "aplay", "argv": ["-q", str(self.audio)]}
        )

    def test_first_executable_with_same_name_on_path_controls_playback(self):
        self.install_player("paplay", status=23)
        later = self.root / "more player tools"
        later.mkdir()
        later_record = self.root / "later invocation"
        later_player = later / "paplay"
        later_player.write_text(
            f"#!/bin/sh\nprintf '%s\\n' \"$@\" > {shlex.quote(str(later_record))}\n",
            encoding="utf-8",
        )
        later_player.chmod(0o755)
        path_entries = [str(self.bin), str(later)]

        errors = io.StringIO()
        with (
            patch.dict(os.environ, {"PATH": os.pathsep.join(path_entries)}),
            contextlib.redirect_stderr(errors),
        ):
            self.assertIs(audio_player.play(self.audio), False)
        self.assertEqual(
            errors.getvalue(), f"paplay exited 23; saved to {self.audio}\n"
        )
        self.assertEqual(
            self.recorded_call(), {"player": "paplay", "argv": [str(self.audio)]}
        )
        self.assertFalse(later_record.exists())

        self.record.unlink()
        with patch.dict(os.environ, {"PATH": os.pathsep.join(reversed(path_entries))}):
            self.assertIs(audio_player.play(self.audio), True)
        self.assertEqual(later_record.read_text(encoding="utf-8"), f"{self.audio}\n")
        self.assertFalse(self.record.exists())

    def test_missing_interpreter_can_leave_a_later_copy_of_the_same_player_usable(self):
        later = self.root / "more player tools"
        later.mkdir()
        self.install_player("paplay").rename(later / "paplay")
        self.install_player("aplay")
        broken = self.bin / "paplay"
        broken.write_text("#!./missing-player-interpreter\n", encoding="utf-8")
        broken.chmod(0o755)

        result = self.play_from_temp_directory(
            self.audio, search_path=os.pathsep.join((str(self.bin), str(later)))
        )

        self.assertEqual(result.stdout, "True\n")
        self.assertEqual(result.stderr, "")
        self.assertEqual(
            self.recorded_call(), {"player": "paplay", "argv": [str(self.audio)]}
        )

    def test_invalid_format_can_leave_a_later_copy_of_the_same_player_usable(self):
        later = self.root / "more player tools"
        later.mkdir()
        launches = self.root / "player launches"
        self.install_player("aplay", status=61, trace=launches).rename(later / "aplay")
        self.install_player("ffplay", trace=launches)

        # Executable shell text without a shebang is not a native executable.
        # The process launcher must not interpret it as a shell script.
        invalid_format = self.bin / "aplay"
        invalid_format.write_text("exit 62\n", encoding="utf-8")
        invalid_format.chmod(0o755)
        search_path = os.pathsep.join((str(self.bin), str(later)))

        result = self.play_from_temp_directory(self.audio, search_path=search_path)

        self.assertEqual(result.stdout, "False\n")
        self.assertEqual(result.stderr, f"aplay exited 61; saved to {self.audio}\n")
        self.assertEqual(launches.read_text(encoding="utf-8"), "aplay\n")
        self.assertEqual(
            self.recorded_call(), {"player": "aplay", "argv": ["-q", str(self.audio)]}
        )

    def test_later_missing_interpreter_does_not_hide_earlier_exec_format_error(self):
        later = self.root / "more player tools"
        later.mkdir()
        invalid_format = self.bin / "aplay"
        invalid_format.write_text("not an executable format\n", encoding="utf-8")
        invalid_format.chmod(0o755)
        missing_interpreter = later / "aplay"
        missing_interpreter.write_text(
            "#!./missing-player-interpreter\n", encoding="utf-8"
        )
        missing_interpreter.chmod(0o755)
        self.install_player("ffplay")  # Only ffplay can write the invocation record.

        result = self.play_from_temp_directory(
            self.audio, search_path=os.pathsep.join((str(self.bin), str(later)))
        )

        launch_error = OSError(errno.ENOEXEC, os.strerror(errno.ENOEXEC), "aplay")
        self.assertEqual(result.stdout, "False\n")
        self.assertEqual(
            result.stderr,
            f"playback aborted ({launch_error}); file is at {self.audio}\n",
        )
        self.assertFalse(self.record.exists())

    def test_removing_only_player_reports_no_player_and_preserves_audio(self):
        player = self.install_player("aplay")
        saved_audio = self.audio.read_bytes()
        self.assertIs(audio_player.has_player(), True)
        self.assertIs(audio_player.play(self.audio), True)

        player.unlink()
        self.assertIs(audio_player.has_player(), False)
        errors = io.StringIO()
        with contextlib.redirect_stderr(errors):
            self.assertIs(audio_player.play(self.audio), False)

        self.assertEqual(
            errors.getvalue(),
            "no audio player found (tried " + "/".join(PLAYERS) + ")\n"
            f"saved to {self.audio}; play manually with your preferred tool.\n",
        )
        self.assertEqual(self.audio.read_bytes(), saved_audio)

    def test_player_installed_after_lookup_miss_is_used_on_next_playback(self):
        self.assertIs(audio_player.has_player(), False)
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertIs(audio_player.play(self.audio), False)

        self.install_player("aplay")

        self.assertIs(audio_player.has_player(), True)
        self.assertIs(audio_player.play(self.audio), True)
        self.assertEqual(
            self.recorded_call(), {"player": "aplay", "argv": ["-q", str(self.audio)]}
        )

    def test_only_non_executable_candidate_is_not_a_player(self):
        self.install_player("paplay", executable=False)
        self.assertIsNone(audio_player.find_player())
        self.assertIs(audio_player.has_player(), False)
        errors = io.StringIO()
        with contextlib.redirect_stderr(errors):
            self.assertIs(audio_player.play(self.audio), False)
        self.assertEqual(
            errors.getvalue(),
            "no audio player found (tried " + "/".join(PLAYERS) + ")\n"
            f"saved to {self.audio}; play manually with your preferred tool.\n",
        )

    def test_only_player_becomes_unavailable_when_execute_permission_is_revoked(self):
        player = self.install_player("aplay")
        self.assertIs(audio_player.play(self.audio), True)
        player.chmod(0o644)

        self.assertIsNone(audio_player.find_player())
        self.assertIs(audio_player.has_player(), False)
        with contextlib.redirect_stderr(io.StringIO()) as errors:
            self.assertIs(audio_player.play(self.audio), False)

        self.assertEqual(
            errors.getvalue(),
            f"no audio player found (tried {'/'.join(PLAYERS)})\n"
            f"saved to {self.audio}; play manually with your preferred tool.\n",
        )

    def test_nonzero_exit_returns_false_without_trying_another_player(self):
        fallback_launches = self.root / "fallback launches"
        self.install_player("aplay", trace=fallback_launches)
        for status in (1, 7, 127):
            with self.subTest(status=status):
                fallback_launches.unlink(missing_ok=True)
                self.install_player("paplay", status=status)
                errors, output = io.StringIO(), io.StringIO()
                with (
                    contextlib.redirect_stderr(errors),
                    contextlib.redirect_stdout(output),
                ):
                    self.assertIs(audio_player.play(self.audio), False)
                self.assertEqual(
                    errors.getvalue(),
                    f"paplay exited {status}; saved to {self.audio}\n",
                )
                self.assertEqual(output.getvalue(), "")
                self.assertFalse(fallback_launches.exists())
                self.assertEqual(self.recorded_call()["player"], "paplay")

    def test_fallback_exits_126_and_127_are_reported_as_player_failures(self):
        self.install_player("paplay", executable=False)
        unexpected_call = self.root / "ffplay invocation"
        other_player = self.bin / "ffplay"
        other_player.write_text(
            f"#!/bin/sh\n: > {shlex.quote(str(unexpected_call))}\n",
            encoding="utf-8",
        )
        other_player.chmod(0o755)

        for status in (126, 127):
            with self.subTest(status=status):
                self.record.unlink(missing_ok=True)
                self.install_player("aplay", status=status)

                with contextlib.redirect_stderr(io.StringIO()) as errors:
                    self.assertIs(audio_player.play(self.audio), False)

                self.assertEqual(
                    errors.getvalue(), f"aplay exited {status}; saved to {self.audio}\n"
                )
                self.assertEqual(
                    self.recorded_call(),
                    {"player": "aplay", "argv": ["-q", str(self.audio)]},
                )
                self.assertFalse(unexpected_call.exists())

    def test_normal_fallback_exit_130_keeps_its_positive_status(self):
        self.install_player("aplay", executable=False)
        launches = self.root / "player launches"
        self.install_player("ffplay", status=130, trace=launches)
        self.install_player("mpg123", trace=launches)

        with contextlib.redirect_stderr(io.StringIO()) as errors:
            self.assertIs(audio_player.play(self.audio), False)

        self.assertEqual(
            errors.getvalue(), f"ffplay exited 130; saved to {self.audio}\n"
        )
        self.assertEqual(launches.read_text(encoding="utf-8"), "ffplay\n")
        self.assertEqual(
            self.recorded_call(),
            {
                "player": "ffplay",
                "argv": ["-nodisp", "-autoexit", "-loglevel", "quiet", str(self.audio)],
            },
        )

    def test_noisy_player_failure_reports_only_the_playback_diagnostic(self):
        self.install_player("aplay")  # Only the fallback writes the invocation record.
        player = self.bin / "paplay"
        player.write_text(
            _python_launcher(
                "import sys\n"
                "print('player stdout')\n"
                "print('player stderr', file=sys.stderr)\n"
                "raise SystemExit(7)\n"
            ),
            encoding="utf-8",
        )
        player.chmod(0o755)
        result = self.play_from_temp_directory(self.audio, search_path=str(self.bin))

        self.assertEqual(result.stdout, "False\n")
        self.assertEqual(result.stderr, f"paplay exited 7; saved to {self.audio}\n")
        self.assertFalse(self.record.exists())

    def test_nonzero_player_exit_leaves_piped_input_available_to_caller(self):
        player = self.bin / "paplay"
        player.write_text("#!/bin/sh\nIFS= read -r line\nexit 19\n", encoding="utf-8")
        player.chmod(0o755)
        pending_input = "pending CLI input\n"
        probe = (
            "import sys\n"
            "from pathlib import Path\n"
            "from venice import audio_player\n"
            "print(repr(audio_player.play(Path(sys.argv[1]))))\n"
            "sys.stdout.write(sys.stdin.read())\n"
        )
        import_root = Path(audio_player.__file__).resolve().parents[1]

        result = subprocess.run(
            [sys.executable, "-c", probe, str(self.audio)],
            env={
                **os.environ,
                "PYTHONPATH": str(import_root),
                "PYTHONIOENCODING": "utf-8",
            },
            input=pending_input,
            capture_output=True,
            encoding="utf-8",
            check=True,
            timeout=10,
        )

        self.assertEqual(result.stdout, f"False\n{pending_input}")
        self.assertEqual(result.stderr, f"paplay exited 19; saved to {self.audio}\n")

    def test_nonzero_fallback_exit_preserves_audio_and_runs_only_selected_player(self):
        self.install_player("aplay", status=255)
        unexpected_call = self.root / "unexpected ffplay invocation"
        fallback = self.bin / "ffplay"
        fallback.write_text(
            f"#!/bin/sh\n: > {shlex.quote(str(unexpected_call))}\n",
            encoding="utf-8",
        )
        fallback.chmod(0o755)
        saved_audio = self.audio.read_bytes()
        errors = io.StringIO()

        with contextlib.redirect_stderr(errors):
            self.assertIs(audio_player.play(self.audio), False)

        self.assertEqual(
            errors.getvalue(), f"aplay exited 255; saved to {self.audio}\n"
        )
        self.assertFalse(unexpected_call.exists())
        self.assertEqual(self.audio.read_bytes(), saved_audio)

    def test_failed_player_is_only_retried_by_a_new_play_call(self):
        self.install_player("ffplay")
        attempts = self.root / "play attempts"
        quoted_attempts = shlex.quote(str(attempts))
        player = self.bin / "aplay"
        player.write_text(
            "#!/bin/sh\n"
            f"if [ -e {quoted_attempts} ]; then status=0; else status=34; fi\n"
            f"printf '%s\\n' \"$@\" >> {quoted_attempts}\n"
            'exit "$status"\n',
            encoding="utf-8",
        )
        player.chmod(0o755)
        expected_call = f"-q\n{self.audio}\n"

        with contextlib.redirect_stderr(io.StringIO()) as errors:
            self.assertIs(audio_player.play(self.audio), False)
        self.assertEqual(errors.getvalue(), f"aplay exited 34; saved to {self.audio}\n")
        self.assertEqual(attempts.read_text(encoding="utf-8"), expected_call)
        self.assertFalse(self.record.exists())

        with contextlib.redirect_stderr(io.StringIO()) as errors:
            self.assertIs(audio_player.play(self.audio), True)
        self.assertEqual(errors.getvalue(), "")
        self.assertEqual(attempts.read_text(encoding="utf-8"), expected_call * 2)
        self.assertFalse(self.record.exists())

    def test_tts_explicit_play_failure_still_reports_saved_audio_and_exits_zero(self):
        self.install_player("aplay", status=42)
        output = self.root / "generated speech.wav"
        with FakeVenice() as api:
            api.set_models(
                "tts",
                [
                    {
                        "id": "tts-kokoro",
                        "type": "tts",
                        "model_spec": {
                            "supported_formats": ["wav"],
                            "default_format": "wav",
                        },
                    }
                ],
            )
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "venice",
                    "tts",
                    "Example text",
                    "--yes",
                    "--no-balance",
                    "--play",
                    "--output",
                    str(output),
                ],
                cwd=self.root,
                env=build_env(self.root, base_url=api.base_url),
                capture_output=True,
                encoding="utf-8",
                check=False,
                timeout=10,
            )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, f"{output.resolve()}\n")
        self.assertEqual(
            result.stderr.splitlines()[-2:],
            [
                f"wrote {len(WAV_BYTES)} bytes to {output.resolve()}",
                f"aplay exited 42; saved to {output}",
            ],
        )
        self.assertEqual(output.read_bytes(), WAV_BYTES)
        self.assertEqual(
            self.recorded_call(), {"player": "aplay", "argv": ["-q", str(output)]}
        )

    def test_tts_explicit_play_without_executable_player_still_saves_audio(self):
        with FakeVenice() as api:
            api.set_models(
                "tts",
                [
                    {
                        "id": "tts-kokoro",
                        "type": "tts",
                        "model_spec": {
                            "supported_formats": ["wav"],
                            "default_format": "wav",
                        },
                    }
                ],
            )
            for scenario in ("empty PATH directory", "non-executable paplay"):
                with self.subTest(scenario=scenario):
                    if scenario == "non-executable paplay":
                        self.install_player("paplay", executable=False)
                    output = self.root / f"{scenario} speech.wav"
                    result = subprocess.run(
                        [
                            sys.executable,
                            "-m",
                            "venice",
                            "tts",
                            "Example text",
                            "--yes",
                            "--no-balance",
                            "--play",
                            "--output",
                            str(output),
                        ],
                        cwd=self.root,
                        env=build_env(self.root, base_url=api.base_url),
                        capture_output=True,
                        encoding="utf-8",
                        check=False,
                        timeout=10,
                    )

                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertEqual(result.stdout, f"{output.resolve()}\n")
                    self.assertEqual(
                        result.stderr.splitlines(keepends=True)[-3:],
                        [
                            f"wrote {len(WAV_BYTES)} bytes to {output.resolve()}\n",
                            f"no audio player found (tried {'/'.join(PLAYERS)})\n",
                            f"saved to {output}; play manually with your preferred tool.\n",
                        ],
                    )
                    self.assertEqual(output.read_bytes(), WAV_BYTES)

    def test_tts_terminal_auto_play_requires_an_executable_player(self):
        self.install_player("paplay", executable=False)
        with FakeVenice() as api:
            api.set_models(
                "tts",
                [
                    {
                        "id": "tts-kokoro",
                        "type": "tts",
                        "model_spec": {
                            "supported_formats": ["wav"],
                            "default_format": "wav",
                        },
                    }
                ],
            )
            for has_fallback in (False, True):
                with self.subTest(executable_aplay=has_fallback):
                    if has_fallback:
                        self.install_player("aplay", status=23)
                    output = self.root / f"terminal speech {has_fallback}.wav"
                    # Only stdout needs a terminal. Capture stderr separately.
                    master, terminal = os.openpty()
                    try:
                        result = subprocess.run(
                            [
                                sys.executable,
                                "-m",
                                "venice",
                                "tts",
                                "Example text",
                                "--yes",
                                "--no-balance",
                                "--output",
                                str(output),
                            ],
                            cwd=self.root,
                            env=build_env(self.root, base_url=api.base_url),
                            stdin=subprocess.DEVNULL,
                            stdout=terminal,
                            stderr=subprocess.PIPE,
                            encoding="utf-8",
                            check=False,
                            timeout=10,
                        )
                    finally:
                        os.close(terminal)
                        os.close(master)

                    self.assertEqual(result.returncode, 0, result.stderr)
                    expected = [f"wrote {len(WAV_BYTES)} bytes to {output.resolve()}"]
                    if has_fallback:
                        expected.append(f"aplay exited 23; saved to {output}")
                    self.assertEqual(result.stderr.splitlines()[1:], expected)
                    self.assertEqual(output.read_bytes(), WAV_BYTES)
                    if has_fallback:
                        self.assertEqual(
                            self.recorded_call(),
                            {"player": "aplay", "argv": ["-q", str(output)]},
                        )

    def test_tts_terminal_auto_play_ignores_an_executable_named_pipe(self):
        pipe = self.bin / "paplay"
        os.mkfifo(pipe)
        pipe.chmod(0o755)
        output = self.root / "speech with spaces.wav"
        master, terminal = os.openpty()
        self.addCleanup(os.close, master)
        self.addCleanup(os.close, terminal)

        with FakeVenice() as api:
            api.set_models(
                "tts",
                [
                    {
                        "id": "tts-kokoro",
                        "type": "tts",
                        "model_spec": {
                            "supported_formats": ["wav"],
                            "default_format": "wav",
                        },
                    }
                ],
            )
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "venice",
                    "tts",
                    "Example text",
                    "--yes",
                    "--no-balance",
                    "--output",
                    str(output),
                ],
                cwd=self.root,
                env=build_env(self.root, base_url=api.base_url),
                stdin=subprocess.DEVNULL,
                stdout=terminal,
                stderr=subprocess.PIPE,
                encoding="utf-8",
                check=False,
                timeout=10,
            )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(output.read_bytes(), WAV_BYTES)
        self.assertEqual(
            result.stderr.splitlines()[1:],
            [f"wrote {len(WAV_BYTES)} bytes to {output.resolve()}"],
        )

    def test_tts_terminal_auto_play_keeps_audio_when_fallback_cannot_launch(self):
        pipe = self.bin / "paplay"
        os.mkfifo(pipe)
        pipe.chmod(0o755)
        player = self.bin / "aplay"
        player.write_text("#!./missing-player-interpreter\n", encoding="utf-8")
        player.chmod(0o755)
        self.install_player("ffplay")  # Only ffplay can write the invocation record.
        output = self.root / "speech with spaces.wav"
        master, terminal = os.openpty()
        self.addCleanup(os.close, master)
        self.addCleanup(os.close, terminal)

        with FakeVenice() as api:
            api.set_models(
                "tts",
                [
                    {
                        "id": "tts-kokoro",
                        "type": "tts",
                        "model_spec": {
                            "supported_formats": ["wav"],
                            "default_format": "wav",
                        },
                    }
                ],
            )
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "venice",
                    "tts",
                    "Example text",
                    "--yes",
                    "--no-balance",
                    "--output",
                    str(output),
                ],
                cwd=self.root,
                env=build_env(self.root, base_url=api.base_url),
                stdin=subprocess.DEVNULL,
                stdout=terminal,
                stderr=subprocess.PIPE,
                encoding="utf-8",
                check=False,
                timeout=10,
            )

        launch_error = OSError(errno.ENOENT, os.strerror(errno.ENOENT), "aplay")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            result.stderr.splitlines()[1:],
            [
                f"wrote {len(WAV_BYTES)} bytes to {output.resolve()}",
                f"playback aborted ({launch_error}); file is at {output}",
            ],
        )
        self.assertEqual(output.read_bytes(), WAV_BYTES)
        self.assertFalse(self.record.exists())

    def test_tts_no_play_overrides_terminal_auto_play(self):
        self.install_player("paplay", executable=False)
        self.install_player("aplay", status=41)
        output = self.root / "silent speech.wav"
        master, terminal = os.openpty()
        self.addCleanup(os.close, master)
        self.addCleanup(os.close, terminal)

        with FakeVenice() as api:
            api.set_models(
                "tts",
                [
                    {
                        "id": "tts-kokoro",
                        "type": "tts",
                        "model_spec": {
                            "supported_formats": ["wav"],
                            "default_format": "wav",
                        },
                    }
                ],
            )
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "venice",
                    "tts",
                    "Example text",
                    "--yes",
                    "--no-balance",
                    "--no-play",
                    "--output",
                    str(output),
                ],
                cwd=self.root,
                env=build_env(self.root, base_url=api.base_url),
                stdin=subprocess.DEVNULL,
                stdout=terminal,
                stderr=subprocess.PIPE,
                encoding="utf-8",
                check=False,
                timeout=10,
            )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(self.record.exists())
        self.assertEqual(
            result.stderr.splitlines()[1:],
            [f"wrote {len(WAV_BYTES)} bytes to {output.resolve()}"],
        )
        self.assertEqual(output.read_bytes(), WAV_BYTES)

    def test_tts_with_piped_stdout_plays_saved_audio_only_when_requested(self):
        played = self.root / "audio read by player.wav"
        player = self.bin / "aplay"
        player.write_text(
            _python_launcher(
                "from pathlib import Path\n"
                "import sys\n"
                f"Path({str(played)!r}).write_bytes(Path(sys.argv[-1]).read_bytes())\n"
                "raise SystemExit(34)\n"
            ),
            encoding="utf-8",
        )
        player.chmod(0o755)
        master, terminal = os.openpty()
        self.addCleanup(os.close, master)
        self.addCleanup(os.close, terminal)
        with FakeVenice() as api:
            api.set_models(
                "tts",
                [
                    {
                        "id": "tts-kokoro",
                        "type": "tts",
                        "model_spec": {
                            "supported_formats": ["wav"],
                            "default_format": "wav",
                        },
                    }
                ],
            )
            for mode, playback_flags in (("default", ()), ("explicit", ("--play",))):
                with self.subTest(mode=mode):
                    output = self.root / f"piped speech {mode}.wav"
                    result = subprocess.run(
                        [
                            sys.executable,
                            "-m",
                            "venice",
                            "tts",
                            "Example text",
                            "--yes",
                            "--no-balance",
                            "--output",
                            str(output),
                            *playback_flags,
                        ],
                        cwd=self.root,
                        env=build_env(self.root, base_url=api.base_url),
                        stdin=terminal,
                        capture_output=True,
                        encoding="utf-8",
                        check=False,
                        timeout=10,
                    )

                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertEqual(result.stdout, f"{output.resolve()}\n")
                    self.assertEqual(output.read_bytes(), WAV_BYTES)
                    expected_errors = [
                        f"wrote {len(WAV_BYTES)} bytes to {output.resolve()}"
                    ]
                    played_audio = played.read_bytes() if played.exists() else None
                    if playback_flags:
                        self.assertEqual(played_audio, WAV_BYTES)
                        expected_errors.append(f"aplay exited 34; saved to {output}")
                    else:
                        self.assertIsNone(played_audio)
                    self.assertEqual(result.stderr.splitlines()[1:], expected_errors)

    def test_signaled_fallback_reports_its_name_and_returns_false(self):
        self.install_player("ffplay")
        player = self.bin / "aplay"
        player.write_text(
            _python_launcher(
                "import signal\n"
                "signal.signal(signal.SIGTERM, signal.SIG_DFL)\n"
                "signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGTERM})\n"
                "signal.raise_signal(signal.SIGTERM)\n"
            ),
            encoding="utf-8",
        )
        player.chmod(0o755)

        errors = io.StringIO()
        with contextlib.redirect_stderr(errors):
            self.assertIs(audio_player.play(self.audio), False)
        self.assertEqual(
            errors.getvalue(),
            f"aplay exited {-signal.SIGTERM}; saved to {self.audio}\n",
        )
        self.assertFalse(self.record.exists())

    def test_sigint_delivered_only_to_player_is_reported_as_a_signal_exit(self):
        self.install_player("aplay")  # Only the fallback writes the invocation record.
        player = self.bin / "paplay"
        player.write_text(
            _python_launcher(
                "import signal\n"
                "signal.signal(signal.SIGINT, signal.SIG_DFL)\n"
                "signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGINT})\n"
                "signal.raise_signal(signal.SIGINT)\n"
            ),
            encoding="utf-8",
        )
        player.chmod(0o755)
        saved_audio = self.audio.read_bytes()
        errors = io.StringIO()

        with contextlib.redirect_stderr(errors):
            self.assertIs(audio_player.play(self.audio), False)

        self.assertEqual(
            errors.getvalue(),
            f"paplay exited {-signal.SIGINT}; saved to {self.audio}\n",
        )
        self.assertFalse(self.record.exists())
        self.assertEqual(self.audio.read_bytes(), saved_audio)

    def test_ctrl_c_during_playback_returns_false_and_keeps_audio_file(self):
        self.install_player("aplay")
        player = self.bin / "paplay"
        player.write_text(
            _python_launcher(
                "import os, signal\n"
                "signal.signal(signal.SIGINT, signal.SIG_DFL)\n"
                "os.killpg(os.getpgrp(), signal.SIGINT)\n"
            ),
            encoding="utf-8",
        )
        player.chmod(0o755)
        probe = (
            "import signal, sys\n"
            "from pathlib import Path\n"
            "from venice import audio_player\n"
            "signal.signal(signal.SIGINT, signal.default_int_handler)\n"
            "signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGINT})\n"
            "print(repr(audio_player.play(Path(sys.argv[1]))))\n"
        )
        import_root = Path(audio_player.__file__).resolve().parents[1]
        # Deliver terminal-style SIGINT only to the playback probe and its player.
        result = subprocess.run(
            [sys.executable, "-c", probe, str(self.audio)],
            env={
                **os.environ,
                "PYTHONPATH": str(import_root),
                "PYTHONIOENCODING": "utf-8",
            },
            start_new_session=True,
            capture_output=True,
            encoding="utf-8",
            check=True,
            timeout=10,
        )

        self.assertEqual(result.stdout, "False\n")
        self.assertEqual(
            result.stderr, f"playback aborted (); file is at {self.audio}\n"
        )
        self.assertFalse(self.record.exists())
        self.assertTrue(self.audio.is_file())

    def test_invalid_executable_returns_false_without_trying_another_player(self):
        self.install_player("aplay")
        path = self.bin / "paplay"
        path.write_bytes(b"this is not an executable format\n")
        path.chmod(0o755)
        self.assertIs(audio_player.has_player(), True)
        errors, output = io.StringIO(), io.StringIO()
        with contextlib.redirect_stderr(errors), contextlib.redirect_stdout(output):
            self.assertIs(audio_player.play(self.audio), False)
        # The OS error text varies; the diagnostic must still identify the
        # aborted playback and the saved file without contaminating stdout.
        self.assertTrue(errors.getvalue().startswith("playback aborted ("))
        self.assertTrue(errors.getvalue().endswith(f"); file is at {self.audio}\n"))
        self.assertIn("paplay", errors.getvalue())
        self.assertEqual(output.getvalue(), "")
        self.assertFalse(self.record.exists())

    def test_fallback_launch_failure_does_not_try_the_next_player(self):
        self.install_player("paplay", executable=False)
        self.install_player("ffplay")  # Only ffplay can write the invocation record.
        player = self.bin / "aplay"
        player.write_text("#!/bin/sh/venice-test-interpreter\n", encoding="utf-8")
        player.chmod(0o755)

        with contextlib.redirect_stderr(io.StringIO()) as errors:
            self.assertIs(audio_player.play(self.audio), False)

        launch_error = OSError(errno.ENOTDIR, os.strerror(errno.ENOTDIR), "aplay")
        self.assertEqual(
            errors.getvalue(),
            f"playback aborted ({launch_error}); file is at {self.audio}\n",
        )
        self.assertFalse(self.record.exists())

    @unittest.skipUnless(sys.platform == "linux", "Linux exec reports ETXTBSY")
    def test_busy_player_fails_without_fallback_and_works_after_writer_closes(self):
        player = self.install_player("aplay")
        self.install_player("ffplay")
        errors = io.StringIO()

        with player.open("r+b"), contextlib.redirect_stderr(errors):
            self.assertIs(audio_player.play(self.audio), False)

        launch_error = OSError(errno.ETXTBSY, os.strerror(errno.ETXTBSY), "aplay")
        self.assertEqual(
            errors.getvalue(),
            f"playback aborted ({launch_error}); file is at {self.audio}\n",
        )
        self.assertFalse(self.record.exists())

        with contextlib.redirect_stderr(io.StringIO()) as errors:
            self.assertIs(audio_player.play(self.audio), True)

        self.assertEqual(errors.getvalue(), "")
        self.assertEqual(
            self.recorded_call(), {"player": "aplay", "argv": ["-q", str(self.audio)]}
        )

    def test_unusable_interpreter_returns_false_and_preserves_saved_audio(self):
        self.install_player("aplay")
        player = self.bin / "paplay"
        # The executable passes PATH discovery, but /bin/sh is not a directory.
        player.write_text("#!/bin/sh/venice-test-interpreter\n", encoding="utf-8")
        player.chmod(0o755)
        saved_audio = self.audio.read_bytes()

        selected, _ = audio_player.find_player()
        self.assertEqual(selected, "paplay")
        errors = io.StringIO()
        with contextlib.redirect_stderr(errors):
            self.assertIs(audio_player.play(self.audio), False)

        launch_error = OSError(errno.ENOTDIR, os.strerror(errno.ENOTDIR), "paplay")
        self.assertEqual(
            errors.getvalue(),
            f"playback aborted ({launch_error}); file is at {self.audio}\n",
        )
        self.assertFalse(self.record.exists())
        self.assertEqual(self.audio.read_bytes(), saved_audio)

    def test_missing_interpreter_reports_launch_failure_and_preserves_audio(self):
        self.install_player("aplay")
        player = self.bin / "paplay"
        # The executable exists on PATH. Its interpreter is absent from the probe's cwd.
        player.write_text("#!./missing-player-interpreter\n", encoding="utf-8")
        player.chmod(0o755)
        saved_audio = self.audio.read_bytes()

        result = self.play_from_temp_directory(self.audio)

        launch_error = OSError(errno.ENOENT, os.strerror(errno.ENOENT), "paplay")
        self.assertEqual(result.stdout, "False\n")
        self.assertEqual(
            result.stderr,
            f"playback aborted ({launch_error}); file is at {self.audio}\n",
        )
        self.assertFalse(self.record.exists())
        self.assertEqual(self.audio.read_bytes(), saved_audio)

    def test_non_executable_interpreter_reports_permission_denied(self):
        self.install_player("aplay")
        interpreter = self.root / "player-interpreter"
        interpreter.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        interpreter.chmod(0o644)
        player = self.bin / "paplay"
        player.write_text("#!./player-interpreter\n", encoding="utf-8")
        player.chmod(0o755)
        saved_audio = self.audio.read_bytes()

        result = self.play_from_temp_directory(self.audio)

        launch_error = OSError(errno.EACCES, os.strerror(errno.EACCES), "paplay")
        self.assertEqual(result.stdout, "False\n")
        self.assertEqual(
            result.stderr,
            f"playback aborted ({launch_error}); file is at {self.audio}\n",
        )
        self.assertFalse(self.record.exists())
        self.assertEqual(self.audio.read_bytes(), saved_audio)

    @unittest.skipUnless(sys.platform == "linux", "Linux exec reports ELOOP")
    def test_recursive_interpreter_reports_launch_failure_without_fallback(self):
        self.install_player("aplay")  # Only aplay can write the invocation record.
        interpreter = self.root / "loop-player-interpreter"
        player = self.bin / "paplay"
        # Exec follows the real script interpreters until it detects recursion.
        for script in (player, interpreter):
            script.write_text("#!./loop-player-interpreter\n", encoding="utf-8")
            script.chmod(0o755)
        saved_audio = self.audio.read_bytes()
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(self.root)

        with contextlib.redirect_stderr(io.StringIO()) as errors:
            self.assertIs(audio_player.play(self.audio), False)

        launch_error = OSError(errno.ELOOP, os.strerror(errno.ELOOP), "paplay")
        self.assertEqual(
            errors.getvalue(),
            f"playback aborted ({launch_error}); file is at {self.audio}\n",
        )
        self.assertFalse(self.record.exists())
        self.assertEqual(self.audio.read_bytes(), saved_audio)

    def test_broken_player_symlink_is_unavailable(self):
        (self.bin / "paplay").symlink_to(self.bin / "missing-target")
        self.assertIsNone(audio_player.find_player())
        self.assertIs(audio_player.has_player(), False)
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertIs(audio_player.play(self.audio), False)

    def test_player_symlink_loop_is_skipped_and_fallback_failure_is_reported(self):
        (self.bin / "paplay").symlink_to("loop-target")
        (self.bin / "loop-target").symlink_to("paplay")
        self.install_player("aplay", status=29)
        saved_audio = self.audio.read_bytes()
        errors = io.StringIO()

        selected, _ = audio_player.find_player()
        self.assertEqual(selected, "aplay")
        with contextlib.redirect_stderr(errors):
            self.assertIs(audio_player.play(self.audio), False)

        self.assertEqual(errors.getvalue(), f"aplay exited 29; saved to {self.audio}\n")
        self.assertEqual(
            self.recorded_call(), {"player": "aplay", "argv": ["-q", str(self.audio)]}
        )
        self.assertEqual(self.audio.read_bytes(), saved_audio)

    def test_player_symlink_becomes_available_when_its_target_is_executable(self):
        target_name = "local player implementation"
        (self.bin / "paplay").symlink_to(target_name)
        self.assertIs(audio_player.has_player(), False)

        target = self.install_player(target_name, executable=False)
        self.assertIs(audio_player.has_player(), False)
        target.chmod(0o755)

        self.assertIs(audio_player.has_player(), True)
        self.assertIs(audio_player.play(self.audio), True)
        self.assertEqual(
            self.recorded_call(), {"player": target_name, "argv": [str(self.audio)]}
        )

    def test_player_symlink_is_rechecked_when_its_target_becomes_a_pipe(self):
        target = self.install_player("local player implementation")
        (self.bin / "paplay").symlink_to(target.name)
        self.install_player("aplay", status=56)

        selected, _ = audio_player.find_player()
        self.assertEqual(selected, "paplay")
        self.assertIs(audio_player.play(self.audio), True)
        self.assertEqual(
            self.recorded_call(), {"player": target.name, "argv": [str(self.audio)]}
        )
        self.record.unlink()

        replacement = self.bin / "replacement pipe"
        os.mkfifo(replacement)
        replacement.chmod(0o755)
        replacement.replace(target)

        selected, _ = audio_player.find_player()
        self.assertEqual(selected, "aplay")
        with contextlib.redirect_stderr(io.StringIO()) as errors:
            self.assertIs(audio_player.play(self.audio), False)

        self.assertEqual(errors.getvalue(), f"aplay exited 56; saved to {self.audio}\n")
        self.assertEqual(
            self.recorded_call(), {"player": "aplay", "argv": ["-q", str(self.audio)]}
        )

    def test_spaces_in_player_and_audio_paths_are_single_arguments(self):
        self.install_player("paplay")
        self.assertIs(audio_player.play(self.audio), True)
        self.assertEqual(
            self.recorded_call(),
            {"player": "paplay", "argv": [str(self.audio)]},
        )

    def test_player_opens_spaced_relative_audio_using_the_callers_directory(self):
        # Only the lower-priority player writes the invocation record.
        self.install_player("ffplay")
        audio = Path("saved audio") / self.audio.name
        (self.root / audio.parent).mkdir()
        self.audio.rename(self.root / audio)
        saved_audio = (self.root / audio).read_bytes()
        played = self.root / "played audio"
        player = self.bin / "aplay"
        player.write_text(
            _python_launcher(
                "import sys\n"
                "from pathlib import Path\n"
                "_, audio = sys.argv[1:]\n"
                f"Path({str(played)!r}).write_bytes(Path(audio).read_bytes())\n"
            ),
            encoding="utf-8",
        )
        player.chmod(0o755)

        result = self.play_from_temp_directory(audio)

        self.assertEqual(result.stdout, "True\n")
        self.assertEqual(result.stderr, "")
        self.assertEqual(played.read_bytes(), saved_audio)
        self.assertFalse(self.record.exists())

    def test_player_failure_reports_the_spaced_relative_path_verbatim(self):
        self.install_player("aplay", status=26)
        audio = Path("saved audio") / "speaker's take 2.wav"
        (self.root / audio.parent).mkdir()
        self.audio.rename(self.root / audio)

        result = self.play_from_temp_directory(audio)

        self.assertEqual(result.stdout, "False\n")
        self.assertEqual(result.stderr, f"aplay exited 26; saved to {audio}\n")
        self.assertEqual(
            self.recorded_call(), {"player": "aplay", "argv": ["-q", str(audio)]}
        )

    def test_fallback_opens_spaced_audio_through_a_symlink_and_parent_entry(self):
        physical_parent = self.root / "physical parent"
        child = physical_parent / "child"
        child.mkdir(parents=True)
        (self.root / "linked child").symlink_to(child, target_is_directory=True)
        audio = Path("linked child") / ".." / self.audio.name
        physical_audio = WAV_BYTES + b"physical parent"
        (physical_parent / self.audio.name).write_bytes(physical_audio)
        # The file created by setUp is a different file at the lexical path.
        player = self.bin / "aplay"
        player.write_text(
            _python_launcher(
                "import json, sys\n"
                "from pathlib import Path\n"
                "argv = sys.argv[1:]\n"
                "data = Path(argv[-1]).read_bytes()\n"
                f"Path({str(self.record)!r}).write_text("
                "json.dumps({'argv': argv, 'data': data.hex()}))\n"
                "raise SystemExit(37)\n"
            ),
            encoding="utf-8",
        )
        player.chmod(0o755)

        result = self.play_from_temp_directory(audio)

        self.assertEqual(result.stdout, "False\n")
        self.assertEqual(result.stderr, f"aplay exited 37; saved to {audio}\n")
        self.assertEqual(
            self.recorded_call(),
            {"argv": ["-q", str(audio)], "data": physical_audio.hex()},
        )

    def test_fallback_failure_preserves_spaced_unicode_path_spelling(self):
        self.install_player("aplay", status=41)

        for filename in ("Caf\u00e9 take.wav", "Cafe\u0301 take.wav"):
            with self.subTest(filename=filename):
                # Preserve the UTF-8 bytes even if the parent has an ASCII locale.
                audio = self.audio.with_name(os.fsdecode(filename.encode("utf-8")))
                audio.write_bytes(WAV_BYTES)
                result = self.play_from_temp_directory(audio)
                expected_path = self.audio.with_name(filename)

                self.assertEqual(result.stdout, "False\n")
                self.assertEqual(
                    self.recorded_call(),
                    {"player": "aplay", "argv": ["-q", str(expected_path)]},
                )
                self.assertEqual(
                    result.stderr, f"aplay exited 41; saved to {expected_path}\n"
                )

    @unittest.skipUnless(sys.platform == "linux", "Linux permits non-UTF-8 filenames")
    def test_fallback_preserves_non_utf8_filename_and_exit_status_255(self):
        filename = b"second take \xff.wav"
        audio = self.audio.with_name(os.fsdecode(filename))
        audio.write_bytes(WAV_BYTES)
        player = self.bin / "aplay"
        player.write_text(
            _python_launcher(
                "import json, os, sys\n"
                "from pathlib import Path\n"
                "argv = sys.argv[1:]\n"
                "wav = Path(argv[-1]).read_bytes()\n"
                f"Path({str(self.record)!r}).write_text(json.dumps({{"
                "'argv': [os.fsencode(arg).hex() for arg in argv], "
                "'wav': wav.hex()}))\n"
                "raise SystemExit(255)\n"
            ),
            encoding="utf-8",
        )
        player.chmod(0o755)

        with contextlib.redirect_stderr(io.StringIO()) as errors:
            self.assertIs(audio_player.play(audio), False)

        self.assertEqual(errors.getvalue(), f"aplay exited 255; saved to {audio}\n")
        self.assertEqual(
            self.recorded_call(),
            {
                "argv": [
                    b"-q".hex(),
                    os.path.join(os.fsencode(audio.parent), filename).hex(),
                ],
                "wav": WAV_BYTES.hex(),
            },
        )

    def test_player_reports_missing_audio_and_plays_after_file_is_restored(self):
        self.install_player("aplay")  # Only the fallback writes the invocation record.
        player = self.bin / "paplay"
        played = self.root / "played audio"
        player.write_text(
            _python_launcher(
                "import sys\n"
                "from pathlib import Path\n"
                "(audio,) = sys.argv[1:]\n"
                "try:\n"
                "    data = Path(audio).read_bytes()\n"
                "except FileNotFoundError:\n"
                "    raise SystemExit(31)\n"
                f"Path({str(played)!r}).write_bytes(data)\n"
            ),
            encoding="utf-8",
        )
        player.chmod(0o755)
        audio = self.audio.with_name("mix second take.wav")
        self.audio.rename(audio)
        saved_audio = audio.read_bytes()
        audio.unlink()
        errors = io.StringIO()

        with contextlib.redirect_stderr(errors):
            self.assertIs(audio_player.play(audio), False)

        self.assertEqual(errors.getvalue(), f"paplay exited 31; saved to {audio}\n")
        self.assertFalse(self.record.exists())

        audio.write_bytes(saved_audio)

        self.assertIs(audio_player.play(audio), True)
        self.assertEqual(played.read_bytes(), saved_audio)
        self.assertFalse(self.record.exists())

    def test_working_directory_is_skipped_when_path_has_no_entry_for_it(self):
        self.install_player("paplay").rename(self.root / "paplay")
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(self.root)

        self.assertIsNone(audio_player.find_player())
        self.assertIs(audio_player.has_player(), False)
        with contextlib.redirect_stderr(io.StringIO()) as errors:
            self.assertIs(audio_player.play(self.audio), False)

        self.assertEqual(
            errors.getvalue(),
            f"no audio player found (tried {'/'.join(PLAYERS)})\n"
            f"saved to {self.audio}; play manually with your preferred tool.\n",
        )
        self.assertFalse(self.record.exists())

    def test_explicitly_empty_path_does_not_search_the_working_directory(self):
        self.install_player("paplay").rename(self.root / "paplay")
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(self.root)

        with (
            patch.dict(os.environ, {"PATH": ""}),
            contextlib.redirect_stderr(io.StringIO()) as errors,
        ):
            self.assertIsNone(audio_player.find_player())
            self.assertIs(audio_player.has_player(), False)
            self.assertIs(audio_player.play(self.audio), False)

        self.assertEqual(
            errors.getvalue(),
            f"no audio player found (tried {'/'.join(PLAYERS)})\n"
            f"saved to {self.audio}; play manually with your preferred tool.\n",
        )
        self.assertFalse(self.record.exists())

    def test_empty_path_entry_can_select_a_player_in_the_callers_directory(self):
        self.install_player("paplay").rename(self.root / "paplay")
        self.install_player("paplay", executable=False)
        self.install_player("aplay")
        search_path = os.pathsep.join((str(self.bin), ""))

        result = self.play_from_temp_directory(self.audio, search_path=search_path)

        self.assertEqual(result.stdout, "True\n")
        self.assertEqual(result.stderr, "")
        self.assertEqual(
            self.recorded_call(), {"player": "paplay", "argv": [str(self.audio)]}
        )

    def test_path_with_only_empty_entries_reports_working_directory_player_exit(self):
        launches = self.root / "player launches"
        self.install_player("aplay", status=59, trace=launches).rename(
            self.root / "aplay"
        )

        # A PATH consisting of one separator names the working directory twice.
        result = self.play_from_temp_directory(self.audio, search_path=os.pathsep)

        self.assertEqual(result.stdout, "False\n")
        self.assertEqual(result.stderr, f"aplay exited 59; saved to {self.audio}\n")
        self.assertEqual(launches.read_text(encoding="utf-8"), "aplay\n")
        self.assertEqual(
            self.recorded_call(), {"player": "aplay", "argv": ["-q", str(self.audio)]}
        )

    def test_relative_path_lookup_follows_changes_to_working_directory(self):
        self.install_player("paplay")
        second_directory = self.root / "second working directory"
        second_bin = second_directory / self.bin.name
        second_bin.mkdir(parents=True)
        self.install_player("aplay", status=27).rename(second_bin / "aplay")
        self.addCleanup(os.chdir, Path.cwd())

        with patch.dict(os.environ, {"PATH": self.bin.name}):
            os.chdir(self.root)
            selected, _ = audio_player.find_player()
            self.assertEqual(selected, "paplay")
            self.assertIs(audio_player.play(self.audio), True)
            self.assertEqual(
                self.recorded_call(), {"player": "paplay", "argv": [str(self.audio)]}
            )

            os.chdir(second_directory)
            selected, _ = audio_player.find_player()
            self.assertEqual(selected, "aplay")
            errors = io.StringIO()
            with contextlib.redirect_stderr(errors):
                self.assertIs(audio_player.play(self.audio), False)

        self.assertEqual(errors.getvalue(), f"aplay exited 27; saved to {self.audio}\n")
        self.assertEqual(
            self.recorded_call(), {"player": "aplay", "argv": ["-q", str(self.audio)]}
        )

    def test_fallback_players_receive_exact_arguments_for_spaced_audio_path(self):
        for name, flags in (
            ("aplay", ["-q"]),
            ("mpg123", ["-q"]),
            ("play", ["-q"]),
            ("afplay", []),
        ):
            player = self.install_player(name)
            with self.subTest(player=name):
                self.assertIs(audio_player.play(self.audio), True)
                self.assertEqual(
                    self.recorded_call(),
                    {"player": name, "argv": [*flags, str(self.audio)]},
                )
            player.unlink()

    def test_ffplay_receives_noninteractive_flags_and_literal_audio_path(self):
        self.install_player("ffplay")
        audio = self.audio.with_name("O'Brien's mix [take 2] $draft.wav")
        self.audio.rename(audio)

        self.assertIs(audio_player.play(audio), True)
        self.assertEqual(
            self.recorded_call(),
            {
                "player": "ffplay",
                "argv": ["-nodisp", "-autoexit", "-loglevel", "quiet", str(audio)],
            },
        )

    def test_player_cannot_consume_cli_input_or_write_to_cli_streams(self):
        player = self.install_player("paplay")
        player.write_text(
            _python_launcher(
                "import json\n"
                "from pathlib import Path\n"
                "import sys\n"
                "print('player stdout must stay private')\n"
                "print('player stderr must stay private', file=sys.stderr)\n"
                f"Path({str(self.record)!r}).write_text("
                "json.dumps({'stdin': sys.stdin.read()}))\n"
            ),
            encoding="utf-8",
        )
        # Change actual descriptors: Python's redirect_stdout cannot capture
        # output inherited by a child process. All descriptors are restored
        # even if playback or an assertion fails.
        with (
            tempfile.TemporaryFile() as incoming,
            tempfile.TemporaryFile() as outgoing,
            tempfile.TemporaryFile() as errors,
        ):
            incoming.write(b"CLI input belongs to the user\n")
            incoming.seek(0)
            sys.stdout.flush()
            sys.stderr.flush()
            saved = []
            try:
                for descriptor, stream in enumerate((incoming, outgoing, errors)):
                    saved.append((descriptor, os.dup(descriptor)))
                    os.dup2(stream.fileno(), descriptor)
                result = audio_player.play(self.audio)
            finally:
                for descriptor, original in reversed(saved):
                    os.dup2(original, descriptor)
                    os.close(original)
            self.assertIs(result, True)
            self.assertEqual(self.recorded_call(), {"stdin": ""})
            outgoing.seek(0)
            errors.seek(0)
            self.assertEqual(outgoing.read(), b"")
            self.assertEqual(errors.read(), b"")


if __name__ == "__main__":
    unittest.main()
