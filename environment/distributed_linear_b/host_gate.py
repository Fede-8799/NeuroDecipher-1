"""Fingerprint the numeric runtime and verify the four-runner rendezvous."""
import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import sys
from pathlib import Path

from pilot import torch, np, ATOL, RTOL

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
    conv = torch.nn.functional.conv1d(x, w, padding=1)
    y = conv.log_softmax(dim=1)
    gram = y.flatten(1) @ y.flatten(1).T
    z = torch.logsumexp(gram, dim=0).sum()
    g = torch.autograd.grad(z, (x, w), retain_graph=True)
    stages = torch.autograd.grad(z, (gram, y, conv))
    stage_hashes = {name: hashlib.sha256(t.detach().contiguous().numpy().tobytes()).hexdigest()
                    for name, t in zip(("d_gram", "d_log_softmax", "d_conv"), stages)}
    probe = hashlib.sha256()
    values = []
    for t in (y, z, *g):
        a = t.detach().contiguous().numpy()
        assert np.isfinite(a).all()
        probe.update(a.tobytes())
        values.append(dict(shape=list(a.shape), dtype=str(a.dtype), values=a.reshape(-1).tolist()))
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
                         "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "PYTHONHASHSEED",
                         "MKL_ENABLE_INSTRUCTIONS", "MKL_DYNAMIC", "OMP_DYNAMIC", "OPENBLAS_CORETYPE")},
                    threads=torch.get_num_threads(), interop=torch.get_num_interop_threads(),
                    mkldnn=torch.backends.mkldnn.enabled,
                    deterministic=torch.are_deterministic_algorithms_enabled(), probe=probe.hexdigest(),
                    probe_values=values, stage_hashes=stage_hashes))


def boot_id():
    return digest(Path("/proc/sys/kernel/random/boot_id"))


def verify(root, run, attempt, commit):
    records = [json.loads((root / f"host-{rank}" / "fingerprint.json").read_text())
               for rank in range(COUNT)]
    for rank, record in enumerate(records):
        assert (record["rank"], record["run"], record["attempt"], record["commit"]) == (
            rank, run, attempt, commit), ("stale or misplaced fingerprint", rank)
    assert len({r["host"] for r in records}) == COUNT, "Expected four distinct runner boots"
    # CPU model/flags and byte hashes are provenance, not mathematical equivalence.
    # Retain exact identity for software, libraries, settings and architecture.
    # Compare actual finite probe outputs elementwise using the unchanged pilot
    # tolerance; the full model/Adam gate remains independently mandatory.
    reference = records[0]["stack"]
    audit = []
    ignored = {"cpu", "probe", "probe_values", "stage_hashes"}
    assert all(os.environ.get(k) == v for k, v in reference["env"].items()), "Current runtime does not match negotiated profile"
    for record in records:
        stack = record["stack"]
        rank = record["rank"]
        mismatches = [k for k in sorted((reference.keys() | stack.keys()) - ignored)
                      if reference.get(k) != stack.get(k)]
        if mismatches:
            raise ValueError(f"Runtime stack differs on rank {rank}: {mismatches}")
        arrays = stack["probe_values"]
        expected = reference["probe_values"]
        assert len(arrays) == len(expected) == 4
        h = hashlib.sha256()
        stats = []
        for i, (a, b) in enumerate(zip(arrays, expected)):
            assert a["shape"] == b["shape"] and a["dtype"] == b["dtype"] == "float32"
            x = np.asarray(a["values"], dtype=np.float32).reshape(a["shape"])
            y = np.asarray(b["values"], dtype=np.float32).reshape(b["shape"])
            assert x.size and np.isfinite(x).all() and np.isfinite(y).all()
            h.update(x.tobytes())
            delta = np.abs(x.astype(np.float64)-y.astype(np.float64))
            limit = ATOL + RTOL*np.abs(y.astype(np.float64))
            bad = int(np.count_nonzero(delta > limit))
            stats.append(dict(tensor=i, max_abs=float(delta.max()), max_scaled=float((delta/limit).max()), outside=bad))
        assert h.hexdigest() == stack["probe"], ("probe payload digest", rank)
        audit.append(dict(rank=rank, cpu_equal=stack["cpu"] == reference["cpu"],
                          probe_hash_equal=stack["probe"] == reference["probe"],
                          cpu_model={k: stack["cpu"].get(k) for k in ("vendor_id","cpu family","model","stepping")},
                          stage_hash_equal={k: v == reference["stage_hashes"][k] for k, v in stack["stage_hashes"].items()}, tensors=stats))
    print("PILOT_HOST_NUMERIC_AUDIT", json.dumps(audit, sort_keys=True), flush=True)
    if any(t["outside"] for row in audit for t in row["tensors"]):
        raise ValueError("Cross-host numerical probe outside unchanged pilot tolerance")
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
