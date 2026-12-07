"""Local protocol tests. Transport tests require Python 3.12, hosts use the pinned runtime."""
import hashlib
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from rendezvous import receive


class TransportTest(unittest.TestCase):
    def receive(self, corrupt=False, member="part.pt"):
        data = io.BytesIO()
        with ZipFile(data, "w") as archive:
            archive.writestr(member, b"data")
        blob = data.getvalue()
        receipt = dict(id=42, name="lb-42-1-score-2", expired=False,
                       digest="sha256:" + hashlib.sha256(blob).hexdigest())

        def gh(args, **kwargs):
            if "stdout" in kwargs:
                self.assertTrue(args[-1].endswith("/42/zip"))
                kwargs["stdout"].write(blob + (b"bad" if corrupt else b""))
                return None
            self.assertIn("runs/42/artifacts?name=lb-42-1-score-2", args[-1])
            return SimpleNamespace(stdout=json.dumps(dict(total_count=1, artifacts=[receipt])))

        with TemporaryDirectory() as work, patch.dict(os.environ, dict(
                GITHUB_REPOSITORY="owner/repo", GITHUB_RUN_ID="42", GITHUB_RUN_ATTEMPT="1")), \
                patch("rendezvous.subprocess.run", side_effect=gh):
            dest = Path(work)
            receive("score-2", dest, ["part.pt"], 1)
            self.assertEqual((dest / "part.pt").read_bytes(), b"data")

    def test_transport(self):
        self.receive()

    def test_transport_rejects_changed_bytes(self):
        with self.assertRaisesRegex(ValueError, "digest"):
            self.receive(corrupt=True)

    def test_transport_rejects_wrong_member(self):
        with self.assertRaisesRegex(ValueError, "members"):
            self.receive(member="../part.pt")


class HostTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from host_gate import fingerprint
        with patch.dict(os.environ, dict(GITHUB_RUN_ID="42", GITHUB_RUN_ATTEMPT="1", GITHUB_SHA="abc")):
            cls.real = fingerprint(0)

    def setUp(self):
        self.env = dict(GITHUB_RUN_ID="42", GITHUB_RUN_ATTEMPT="1", GITHUB_SHA="abc",
                        PILOT_MULTIHOST="1", PILOT_REQUIRE_OBJECTIVE_BINDING="1")
        self.environment = patch.dict(os.environ, self.env)
        self.environment.start()
        self.addCleanup(self.environment.stop)
        self.work = TemporaryDirectory()
        self.addCleanup(self.work.cleanup)
        self.root = Path(self.work.name)

    def populate(self, change=None):
        from pilot import save, sha
        real = self.real
        self.assertTrue(real["stack"]["deterministic"])
        self.assertFalse(real["stack"]["mkldnn"])
        save(dict(step=0, rng_protocol="portable-inverted-bernoulli-v1", rng=list(range(5)),
                  run_id="42", attempt="1"), self.root / "init.pt")
        save({}, self.root / "objective.pt")
        for rank in range(4):
            host = f"simulated-host-{rank}"
            record = dict(real, rank=rank, host=host)
            dest = self.root / f"host-{rank}"
            dest.mkdir()
            if rank == 2:
                if change == "cpu":
                    record["stack"] = dict(real["stack"], probe="other")
                elif change == "host":
                    record["host"] = "simulated-host-1"
                elif change == "attempt":
                    record["attempt"] = "0"
            (dest / "fingerprint.json").write_text(json.dumps(record))
            save(dict(step=0, init_sha=sha(self.root / "init.pt"),
                      objective_sha=sha(self.root / "objective.pt"), mode="backward", count=4,
                      rank=rank, host="wrong" if rank == 2 and change == "shard" else host,
                      pid=32, seconds=1, rss=1, items=[(rank, [])]),
                 self.root / f"backward-{rank}" / "part.pt")

    def test_same_pid_allowed_on_distinct_hosts(self):
        from pilot import collect
        self.populate()
        self.assertEqual(len(collect(self.root, "backward", 4)[1]), 4)

    def test_incompatible_host_probe(self):
        from pilot import collect
        self.populate("cpu")
        with self.assertRaisesRegex(ValueError, "probe"):
            collect(self.root, "backward", 4)

    def test_duplicate_runner_rejected(self):
        from pilot import collect
        self.populate("host")
        with self.assertRaisesRegex(AssertionError, "distinct"):
            collect(self.root, "backward", 4)

    def test_stale_attempt_rejected(self):
        from pilot import collect
        self.populate("attempt")
        with self.assertRaisesRegex(AssertionError, "stale"):
            collect(self.root, "backward", 4)

    def test_shard_from_wrong_host_rejected(self):
        from pilot import collect
        self.populate("shard")
        with self.assertRaisesRegex(AssertionError, "provenance"):
            collect(self.root, "backward", 4)
