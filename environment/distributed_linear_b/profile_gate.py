"""Negotiate a common CPU runtime on the same four hosts before expensive work.

Each profile is measured on every host in a fresh process. No rank is discarded
and host_gate's original numeric thresholds and provenance checks remain intact.
"""
import argparse
import json
import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path("exchange")
SCRIPT = "environment/distributed_linear_b/run.sh"
PROFILES = {
    "avx2-strict": {"MKL_CBWR": "AVX2,STRICT", "MKL_ENABLE_INSTRUCTIONS": "AVX2", "OPENBLAS_CORETYPE": "Haswell"},
    "sse42": {"MKL_CBWR": "SSE4_2", "MKL_ENABLE_INSTRUCTIONS": "SSE4_2", "OPENBLAS_CORETYPE": "Nehalem"},
    "compatible": {"MKL_CBWR": "COMPATIBLE", "MKL_ENABLE_INSTRUCTIONS": "SSE4_2", "OPENBLAS_CORETYPE": "Nehalem"},
}
COMMON = {"ATEN_CPU_CAPABILITY": "default", "MKL_DYNAMIC": "FALSE", "OMP_DYNAMIC": "FALSE"}

def env_for(name):
    return dict(COMMON, **PROFILES[name])

def invoke(mode, rank, root, profile):
    return subprocess.run(["bash", SCRIPT, "host-gate", mode, "--rank", str(rank),
                           "--root", str(root)], env=dict(os.environ, **env_for(profile)),
                          check=False, timeout=90)

def capture(rank):
    out = ROOT / f"profile-host-{rank}"
    out.mkdir(parents=True, exist_ok=True)
    for name in PROFILES:
        folder = ROOT / "profile-tests" / name
        try:
            status = invoke("capture", rank, folder, name).returncode
        except subprocess.TimeoutExpired:
            status = -1
        target = out / f"{name}.json"
        if status == 0:
            shutil.copyfile(folder / f"host-{rank}" / "fingerprint.json", target)
        else:
            target.write_text(json.dumps({"error": status, "rank": rank, "profile": name}))
        print("PILOT_PROFILE_CAPTURE", name, rank, status, flush=True)

def select(rank):
    passing = []
    for name in PROFILES:
        folder = ROOT / "profile-tests" / name
        valid = True
        for i in range(4):
            src = ROOT / f"profile-host-{i}" / f"{name}.json"
            record = json.loads(src.read_text())
            if "error" in record:
                valid = False
                continue
            dest = folder / f"host-{i}" / "fingerprint.json"
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dest)
        if valid:
            print("PILOT_PROFILE_VERIFY", name, flush=True)
            try:
                if invoke("verify", rank, folder, name).returncode == 0:
                    passing.append(name)
            except subprocess.TimeoutExpired:
                print("PILOT_PROFILE_TIMEOUT", name, flush=True)
    if not passing:
        raise RuntimeError("No common runtime passed the original cross-host numeric gate")
    selected = passing[0]
    for i in range(4):
        dest = ROOT / f"host-{i}" / "fingerprint.json"
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / "profile-tests" / selected / f"host-{i}" / "fingerprint.json", dest)
    with open(os.environ["GITHUB_ENV"], "a") as out:
        for k, v in env_for(selected).items():
            out.write(f"{k}={v}\n")
    print("PILOT_PROFILE_SELECTED", selected, "passing", passing, flush=True)
    if invoke("verify", rank, ROOT, selected).returncode:
        raise RuntimeError("Selected runtime verification failed")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["capture", "select"])
    p.add_argument("--rank", type=int, required=True, choices=range(4))
    a = p.parse_args()
    (capture if a.mode == "capture" else select)(a.rank)
