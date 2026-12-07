"""Receive immutable Actions artifacts from the current attempt while jobs run."""
import argparse
import hashlib
import json
import os
import subprocess
import tempfile
import time
import zipfile
from pathlib import Path


def receive(kind, dest, names, timeout):
    repo = os.environ["GITHUB_REPOSITORY"]
    run = os.environ["GITHUB_RUN_ID"]
    attempt = os.environ["GITHUB_RUN_ATTEMPT"]
    name = f"lb-{run}-{attempt}-{kind}"
    job_deadline = time.monotonic() + timeout
    while True:
        response = subprocess.run(
            ["gh", "api", "/repos/" + repo + f"/actions/runs/{run}/artifacts?name={name}&per_page=100"],
            capture_output=True, text=True, check=True)
        response = json.loads(response.stdout)
        artifacts = response["artifacts"]
        if artifacts:
            if response["total_count"] != 1 or len(artifacts) != 1:
                raise ValueError(f"Ambiguous artifact {name}")
            artifact = artifacts[0]
            if artifact["name"] != name or artifact["expired"]:
                raise ValueError(f"Invalid artifact {name}")
            break
        if time.monotonic() >= job_deadline:
            raise TimeoutError(name)
        time.sleep(15)

    dest.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryFile() as archive:
        subprocess.run(["gh", "api", f"/repos/{repo}/actions/artifacts/{artifact['id']}/zip"],
                       stdout=archive, check=True)
        archive.seek(0)
        actual = "sha256:" + hashlib.file_digest(archive, "sha256").hexdigest()
        if actual != artifact["digest"]:
            raise ValueError(f"Archive digest mismatch for {name}")
        archive.seek(0)
        with zipfile.ZipFile(archive) as bundle:
            if sorted(bundle.namelist()) != sorted(names):
                raise ValueError(f"Unexpected archive members for {name}")
            for member in names:
                bundle.extract(member, dest)
    print(kind, actual, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("kind")
    cli.add_argument("dest", type=Path)
    cli.add_argument("members", nargs="+")
    cli.add_argument("--timeout", type=int, default=3600)
    a = cli.parse_args()
    receive(a.kind, a.dest, a.members, a.timeout)
