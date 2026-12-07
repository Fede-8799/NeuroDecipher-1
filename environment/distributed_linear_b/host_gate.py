"""Fingerprint the numeric runtime and verify the four-runner rendezvous."""
import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import sys
from pathlib import Path

from pilot import torch, np

COUNT = 4


def digest(path):
    with path.open("rb") as stream:
        h = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
        return h.hexdigest()


def fingerprint(rank):
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    fields = {"vendor_id", "cpu family", "model", "stepping", "microcode", "flags"}
    cpu = []
    for stanza in Path("/proc/cpuinfo").read_text().strip().split("\n\n"):
        info = dict(tuple(s.strip() for s in line.split(":", 1))
                    for line in stanza.splitlines() if ":" in line)
        cpu.append({k: sorted(info[k].split()) if k == "flags" else info[k]
                    for k in fields if k in info})
    assert {"vendor_id", "cpu family", "model", "flags"} <= cpu[0].keys()
    assert all(c == cpu[0] for c in cpu), "Nonuniform processors on runner"
    generator = torch.Generator().manual_seed(74824)
    x = torch.rand((16, 32, 11), generator=generator, requires_grad=True)
    w = torch.rand((20, 32, 3), generator=generator, requires_grad=True)
    y = torch.nn.functional.conv1d(x, w, padding=1).log_softmax(dim=1)
    z = torch.logsumexp(y.flatten(1) @ y.flatten(1).T, dim=0).sum()
    g = torch.autograd.grad(z, (x, w))
    probe = hashlib.sha256()
    for t in (y, z, *g):
        probe.update(t.detach().contiguous().numpy().tobytes())
    lib = Path(torch.__file__).parent / "lib"
    return dict(rank=rank, host=boot_id(), run=os.environ["GITHUB_RUN_ID"],
                attempt=os.environ["GITHUB_RUN_ATTEMPT"], commit=os.environ["GITHUB_SHA"],
                stack=dict(
                    cpu=cpu[0], machine=platform.machine(), libc=platform.libc_ver(),
                    python=platform.python_version(), torch=torch.__version__, numpy=np.__version__,
                    packages={p.metadata["Name"]: p.version for p in importlib.metadata.distributions()},
                    torch_cpu=digest(lib / "libtorch_cpu.so"),
                    numpy_core=digest(Path(np.core._multiarray_umath.__file__)),
                    runtime_lock=digest(Path("environment/distributed_linear_b/vendor.json")),
                    parallel=torch.__config__.parallel_info(),
                    env={k: os.environ.get(k) for k in ("ATEN_CPU_CAPABILITY", "MKL_CBWR",
                         "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "PYTHONHASHSEED")},
                    threads=torch.get_num_threads(), interop=torch.get_num_interop_threads(),
                    mkldnn=torch.backends.mkldnn.enabled,
                    deterministic=torch.are_deterministic_algorithms_enabled(), probe=probe.hexdigest()))


def boot_id():
    return digest(Path("/proc/sys/kernel/random/boot_id"))


def verify(root, run, attempt, commit):
    records = [json.loads((root / f"host-{rank}" / "fingerprint.json").read_text())
               for rank in range(COUNT)]
    for rank, record in enumerate(records):
        assert (record["rank"], record["run"], record["attempt"], record["commit"]) == (
            rank, run, attempt, commit), ("stale or misplaced fingerprint", rank)
    assert len({r["host"] for r in records}) == COUNT, "Expected four distinct runner boots"
    reference = records[0]["stack"]
    mismatches = {r["rank"]: [k for k in sorted(reference.keys() | r["stack"].keys())
                             if reference.get(k) != r["stack"].get(k)]
                  for r in records[1:] if r["stack"] != reference}
    if mismatches:
        raise ValueError(f"Runtime fingerprints differ by rank: {mismatches}")
    return [r["host"] for r in records]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("capture", "verify"))
    p.add_argument("--rank", type=int, choices=range(COUNT))
    p.add_argument("--root", type=Path, default=Path("exchange"))
    args = p.parse_args()
    if args.mode == "capture":
        assert args.rank is not None
        out = args.root / f"host-{args.rank}"
        out.mkdir(parents=True, exist_ok=True)
        (out / "fingerprint.json").write_text(json.dumps(fingerprint(args.rank), sort_keys=True) + "\n")
    else:
        hosts = verify(args.root, os.environ["GITHUB_RUN_ID"], os.environ["GITHUB_RUN_ATTEMPT"],
                       os.environ["GITHUB_SHA"])
        assert hosts[args.rank] == boot_id()
        print("PILOT_HOSTS_VERIFIED", *hosts, flush=True)
