"""Private background-video registry tests (#140)."""
import fcntl
import json
import multiprocessing
import os
import stat
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from venice import config
from venice.commands import _video_jobs


def _call_with_paused_write(operation, args, ready_to_write, resume):
    save = _video_jobs._save

    def pause_before_save(path, doc):
        ready_to_write.set()
        if not resume.wait(20):
            raise TimeoutError("test did not release the registry operation")
        save(path, doc)

    with mock.patch.object(_video_jobs, "_save", side_effect=pause_before_save):
        operation(*args)


def _register_second_job(overlap_observed):
    flock = fcntl.flock

    def signal_on_contention(fd, operation):
        try:
            flock(fd, operation | fcntl.LOCK_NB)
        except BlockingIOError:
            overlap_observed.set()
            flock(fd, operation)

    with mock.patch.object(fcntl, "flock", side_effect=signal_on_contention):
        _video_jobs.remember("second", "m", "https://cdn.example/second")
    overlap_observed.set()


class TestVideoJobRegistry(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "jobs.json"
        env = mock.patch.dict(
            os.environ, {config.ENV_VIDEO_JOBS_FILE: str(self.path)}
        )
        env.start()
        self.addCleanup(env.stop)

    def test_round_trip_is_mode_0600_and_bound_to_queue_and_model(self):
        url = "https://cdn.example/video?signature=secret"
        _video_jobs.remember("queue-1", "model-a", url)
        self.assertEqual(stat.S_IMODE(self.path.stat().st_mode), 0o600)
        self.assertEqual(_video_jobs.lookup("queue-1", "model-a"), url)
        self.assertIsNone(_video_jobs.lookup("queue-1", "model-b"))
        self.assertIsNone(_video_jobs.lookup("queue-2", "model-a"))

    def test_forget_removes_only_the_exact_binding(self):
        _video_jobs.remember("queue-1", "model-a", "https://a.example/v?x=1")
        _video_jobs.remember("queue-2", "model-a", "https://b.example/v?x=2")
        _video_jobs.forget("queue-1", "model-a")
        self.assertIsNone(_video_jobs.lookup("queue-1", "model-a"))
        self.assertIsNotNone(_video_jobs.lookup("queue-2", "model-a"))

    def test_expired_entries_are_pruned_lazily(self):
        with mock.patch("venice.commands._video_jobs.time.time", return_value=100.0):
            _video_jobs.remember("old", "m", "https://old.example/v?secret=x")
        with mock.patch(
            "venice.commands._video_jobs.time.time",
            return_value=100.0 + _video_jobs.MAX_AGE_SECONDS + 1,
        ):
            self.assertIsNone(_video_jobs.lookup("old", "m"))
        self.assertEqual(json.loads(self.path.read_text())["jobs"], {})

    def test_registry_is_bounded_to_newest_entries(self):
        with mock.patch.object(_video_jobs, "MAX_JOBS", 2):
            for i in range(3):
                with mock.patch(
                    "venice.commands._video_jobs.time.time", return_value=float(i + 1)
                ):
                    _video_jobs.remember(
                        f"q{i}", "m", f"https://cdn.example/{i}?signature=secret"
                    )
        with mock.patch("venice.commands._video_jobs.time.time", return_value=3.0):
            self.assertIsNone(_video_jobs.lookup("q0", "m"))
            self.assertIsNotNone(_video_jobs.lookup("q1", "m"))
            self.assertIsNotNone(_video_jobs.lookup("q2", "m"))

    def test_malformed_store_fails_closed_without_overwrite(self):
        self.path.write_text("not json", encoding="utf-8")
        before = self.path.read_bytes()
        with self.assertRaises(_video_jobs.VideoJobStoreError):
            _video_jobs.remember("q", "m", "https://cdn.example/v?secret=x")
        self.assertEqual(self.path.read_bytes(), before)

    def test_non_https_url_is_rejected_without_storing_or_disclosing_query(self):
        url = "http://127.0.0.1/private?signature=secret"
        with self.assertRaises(_video_jobs.VideoJobStoreError) as cm:
            _video_jobs.remember("q", "m", url)
        self.assertFalse(self.path.exists())
        self.assertNotIn("signature", str(cm.exception))
        self.assertNotIn("secret", str(cm.exception))

    def test_custom_parent_permissions_are_not_changed(self):
        parent = self.path.parent
        parent.chmod(0o755)
        _video_jobs.remember("q", "m", "https://cdn.example/v?secret=x")
        self.assertEqual(stat.S_IMODE(parent.stat().st_mode), 0o755)

    def _overlap_with_registration(self, operation, *args):
        context = multiprocessing.get_context("spawn")
        ready_to_write, resume, overlap_observed = (context.Event() for _ in range(3))
        first = context.Process(
            target=_call_with_paused_write,
            args=(operation, args, ready_to_write, resume),
        )
        second = context.Process(target=_register_second_job, args=(overlap_observed,))
        children = []
        try:
            first.start()
            children.append(first)
            self.assertTrue(ready_to_write.wait(15), "first process did not try to save")
            second.start()
            children.append(second)
            # Resume the first write only after the second either encountered
            # the held lock or already committed an overlapping snapshot.
            self.assertTrue(overlap_observed.wait(15), "second process did not reach the registry")
        finally:
            resume.set()
            for child in children:
                child.join(15)
                if child.is_alive():
                    child.kill()
                    child.join(5)
        self.assertEqual([child.exitcode for child in children], [0, 0])
        self.assertEqual(_video_jobs.lookup("second", "m"), "https://cdn.example/second")

    def test_simultaneous_registrations_keep_both_jobs(self):
        self._overlap_with_registration(
            _video_jobs.remember, "first", "m", "https://cdn.example/first",
        )
        self.assertEqual(_video_jobs.lookup("first", "m"), "https://cdn.example/first")

    def test_simultaneous_forget_preserves_unrelated_jobs(self):
        _video_jobs.remember("remove", "m", "https://cdn.example/remove")
        _video_jobs.remember("keep", "m", "https://cdn.example/keep")
        self._overlap_with_registration(_video_jobs.forget, "remove", "m")
        self.assertIsNone(_video_jobs.lookup("remove", "m"))
        self.assertEqual(_video_jobs.lookup("keep", "m"), "https://cdn.example/keep")

    def test_simultaneous_lookup_pruning_preserves_unrelated_jobs(self):
        now = time.time()
        expires_at = now - _video_jobs.MAX_AGE_SECONDS - 1
        with mock.patch.object(_video_jobs.time, "time", return_value=expires_at):
            _video_jobs.remember("expired", "m", "https://cdn.example/expired")
        with mock.patch.object(_video_jobs.time, "time", return_value=now - 10):
            _video_jobs.remember("keep", "m", "https://cdn.example/keep")
        self._overlap_with_registration(_video_jobs.lookup, "keep", "m")
        jobs = json.loads(self.path.read_text(encoding="utf-8"))["jobs"]
        self.assertEqual({entry["queue_id"] for entry in jobs.values()}, {"keep", "second"})

    def test_sibling_lock_is_private_and_keeps_the_same_inode(self):
        path = self.path.parent / "private" / self.path.name
        with mock.patch.dict(os.environ, {config.ENV_VIDEO_JOBS_FILE: str(path)}):
            _video_jobs.remember("first", "m", "https://cdn.example/first")
            lock = path.with_name(path.name + ".lock")
            before = lock.stat()
            self.assertEqual(stat.S_IMODE(path.parent.stat().st_mode), 0o700)
            self.assertEqual(stat.S_IMODE(before.st_mode), 0o600)
            _video_jobs.remember("second", "m", "https://cdn.example/second")
            _video_jobs.forget("first", "m")
            self.assertEqual(lock.stat().st_ino, before.st_ino)
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)

    def test_invalid_url_error_does_not_disclose_the_path(self):
        url = "http://cdn.example/synthetic-signature/video"
        with self.assertRaises(_video_jobs.VideoJobStoreError) as cm:
            _video_jobs.remember("first", "m", url)
        self.assertNotIn("synthetic-signature", str(cm.exception))
        self.assertFalse(self.path.exists())

    def test_invalid_job_identity_does_not_create_registry_directory(self):
        path = self.path.parent / "private" / self.path.name
        with mock.patch.dict(os.environ, {config.ENV_VIDEO_JOBS_FILE: str(path)}):
            for queue_id, model in (("", "m"), ("first", "")):
                with self.subTest(queue_id=queue_id, model=model):
                    with self.assertRaises(_video_jobs.VideoJobStoreError):
                        _video_jobs.remember(queue_id, model, "https://cdn.example/first")
                    self.assertFalse(path.parent.exists())


if __name__ == "__main__":
    unittest.main()
