"""Replay one update with four isolated local workers and a frozen serial oracle."""
import argparse
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from pilot import bounds, collect, load, torch


def run_replay(source, work):
    source = source.resolve()
    work = work.resolve()
    if not os.environ.get("PILOT_REPLAY_RUN") or not os.environ.get("PILOT_REPLAY_ATTEMPT"):
        raise ValueError("Specify the archived run and attempt with PILOT_REPLAY_RUN and PILOT_REPLAY_ATTEMPT")
    _, scores, _, _, digest = collect(source, "score", 4)
    reference = load(source / "reference.pt")
    assert digest == reference["init_sha"]
    work.mkdir(parents=True, exist_ok=False)
    exchange = work / "exchange"
    exchange.mkdir()
    for name in ("init.pt", "reference.pt", "start.json"):
        (exchange / name).symlink_to(source / name)

    script = Path(__file__).with_name("pilot.py").resolve()
    env = dict(os.environ, PILOT_REQUIRE_OBJECTIVE_BINDING="1")

    def run(phase, rank=None):
        name = phase if rank is None else f"{phase}-{rank}"
        out = work / "result" if rank is None else exchange / name
        cmd = [sys.executable, str(script), phase, "--root", str(exchange),
               "--out", str(out), "--count", "4"]
        if rank is not None:
            cmd.extend(("--rank", str(rank)))
        with (work / f"{name}.log").open("w") as log:
            subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)

    # An archived score shard is reusable when every row matches its reference.
    # The objective itself is always computed from the four score shards.
    regenerate = []
    for rank in range(4):
        rank_scores = (scores[i] for i in bounds(4, rank, len(scores)))
        if all(torch.equal(row, reference["logs"][8*i:8*i+len(row)])
               for i, row, _ in rank_scores):
            (exchange / f"score-{rank}").symlink_to(source / f"score-{rank}", target_is_directory=True)
        else:
            regenerate.append(rank)
    del scores, reference
    print(f"Score ranks to regenerate: {regenerate}", flush=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lambda rank: run("score", rank), regenerate))
        run("objective")
        # A changed score shard changes the global VJP seed. Rebuild all ranks.
        list(pool.map(lambda rank: run("backward", rank), range(4)))
    run("finalize")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path, help="Verified archived exchange directory")
    parser.add_argument("--work", required=True, type=Path, help="New directory for replay outputs")
    args = parser.parse_args()
    run_replay(args.source, args.work)
