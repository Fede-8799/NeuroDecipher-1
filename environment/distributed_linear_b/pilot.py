"""Bounded synchronous full-corpus Linear B pilot, using the pinned decoder.
Only the coordinator owns Adam and the flow. All workers are stateless VJP/score workers.
The historical nd trainer is not yet replaced; this is the decoder/transport feasibility gate.
"""
import argparse
import hashlib
import json
import os
import random
import resource
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

# Common CPU dispatch across heterogeneous hosted runners.
os.environ.setdefault("ATEN_CPU_CAPABILITY", "default")
os.environ.setdefault("MKL_CBWR", "COMPATIBLE")

import numpy as np
import torch

# Disable vendor-specific convolution kernels across heterogeneous CPU hosts.
# Keep the model, dtype, four threads, optimizer and equivalence tolerance unchanged.
torch.backends.mkldnn.enabled = False
torch.use_deterministic_algorithms(True)
from mit2019.run import build_model
from mit2019.training import FlowTraining, Schedule
from mit2019.objective import flow_objective
from mit2019.flow import solve_global_flow
from syllabic_gap_sweep import install
from benchmark_inputs import safe_inputs, canonical_hash
from frozen_flow.protocol import TRAIN, VOCAB, DEV

SEED = 74824
SCHEDULE = Schedule(300, 10, 735, 74, 2, 0, 8, .005, "lag2")
ATOL, RTOL = 1e-6, 1e-5


class PortableDropout(torch.nn.Dropout):
    """Same inverted Bernoulli dropout law, using explicit CPU uniform draws.

    Native fused dropout can select different RNG kernels on different CPUs.
    The distributed reference and every worker use this identical implementation.
    """
    def forward(self, x):
        if not self.training or self.p == 0:
            return x
        if self.p == 1:
            return x * 0
        assert x.device.type == 'cpu' and not self.inplace
        names = x.names
        raw = x.rename(None)
        mask = torch.rand(raw.shape, dtype=torch.float32, device='cpu') >= self.p
        return (raw * mask.to(raw.dtype) / (1.0 - self.p)).rename(*names)

def rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def save(x, p):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    t = p.with_suffix(".tmp")
    torch.save(x, t)
    t.replace(p)

def load(p):
    return torch.load(p, map_location="cpu")

def tensor(x):
    return x.rename(None).detach().clone()

def check(a, b, path="root", failures=None):
    """Compare outside the legacy named-tensor torch.max monkey patch.
    Record the actual magnitude and path of every mismatch; never relax the gate.
    """
    own = failures is None
    if own:
        failures = []
    def bad(reason, **kw):
        failures.append(dict(path=path, reason=reason, **kw))
    if isinstance(a, (torch.Tensor, np.ndarray)):
        if isinstance(a, torch.Tensor):
            if not isinstance(b, torch.Tensor):
                bad("type")
            else:
                a = a.rename(None).detach().cpu().numpy()
                b = b.rename(None).detach().cpu().numpy()
        if isinstance(a, np.ndarray):
            if not isinstance(b, np.ndarray) or a.shape != b.shape or a.dtype != b.dtype:
                bad("shape_or_dtype", actual=str((a.shape,a.dtype)), expected=str((getattr(b,"shape",None),getattr(b,"dtype",None))))
            elif np.issubdtype(a.dtype, np.inexact):
                with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
                    good = np.isclose(a,b,rtol=RTOL,atol=ATOL,equal_nan=False)
                    if not np.all(good):
                        af=a.astype(np.float64); bf=b.astype(np.float64)
                        finite=np.isfinite(af)&np.isfinite(bf)
                        delta=np.abs(af[finite]-bf[finite])
                        rel=delta/np.maximum(np.abs(bf[finite]),np.finfo(np.float64).tiny)
                        bad("numeric", count=int(np.count_nonzero(~good)), total=int(a.size),
                            max_abs=float(delta.max()) if delta.size else None,
                            max_rel=float(rel.max()) if rel.size else None,
                            nonfinite_mismatch=int(np.count_nonzero(~good & ~finite)),
                            near_zero_bad=int(np.count_nonzero(~good & finite & (np.abs(bf)<ATOL))))
            elif not np.array_equal(a,b):
                bad("discrete", count=int(np.count_nonzero(a!=b)), total=int(a.size))
    elif isinstance(a, dict):
        if not isinstance(b,dict) or a.keys()!=b.keys():
            bad("keys")
        else:
            for k in a: check(a[k],b[k],path+"."+str(k),failures)
    elif isinstance(a,(list,tuple)):
        if not isinstance(b,(list,tuple)) or len(a)!=len(b):
            bad("sequence")
        else:
            for i,(x,y) in enumerate(zip(a,b)): check(x,y,path+"."+str(i),failures)
    elif a != b:
        bad("value",actual=str(a)[:200],expected=str(b)[:200])
    if own and failures:
        print("PILOT_NUMERIC_MISMATCH",json.dumps(failures,sort_keys=True),flush=True)
        raise AssertionError("Numerical equivalence failed: "+path)
    return failures

def comparison_selftest():
    a=torch.tensor([0.,float("-inf"),1.])
    check(a,a.clone(),"selftest.identical")
    failures=[]
    check(a,torch.tensor([.01,float("-inf"),1.]),"selftest.different",failures)
    assert len(failures)==1 and failures[0]["count"]==1
    failures=[]
    check(a,torch.tensor([0.,float("inf"),1.]),"selftest.infinity",failures)
    assert len(failures)==1 and failures[0]["nonfinite_mismatch"]==1
    print("PILOT_COMPARATOR_SELFTEST_PASS",flush=True)

def model_for(meta, out):
    out.mkdir(parents=True, exist_ok=True)
    install(.5)
    args = SimpleNamespace(out=out, seed=SEED, band=20, threads=4,
                           edit_penalty=3.5, norm_ratio=.2)
    m, g, n, identity, charset = build_model(args, meta["train"] + meta["dev"], meta["candidates"])
    assert isinstance(m.dropout, torch.nn.Dropout)
    m.dropout = PortableDropout(m.dropout.p, inplace=m.dropout.inplace)
    assert len(meta["train"]) == 735 and len(meta["dev"]) == 92
    assert not set(meta["train"]) & set(meta["dev"])
    assert set(meta["candidates"]) == {x for group in identity["greek_aliases"] for x in group}
    assert len(identity["ipa_forms"]) >= 735
    if "identity" in meta:
        assert identity == meta["identity"] and charset == meta["charset"]
    t = FlowTraining(m, g[:735], n[:735], identity["ipa_forms"], SCHEDULE, SEED)
    return t, g[735:], n[735:], identity, charset

def chunks(t):
    return list(zip(t.glyph_ids.split(8), t.lengths.split(8)))

def initial(source, root):
    labels, original = safe_inputs(source)
    train, dev = sorted(labels["train"]), sorted(labels["dev"])
    assert (canonical_hash(train), canonical_hash(original), canonical_hash(dev)) == (TRAIN, VOCAB, DEV)
    train_gold = {y for w in train for y in labels["train"][w]}
    dev_gold = {y for w in dev for y in labels["dev"][w]}
    assert len(dev_gold) == 132
    meta = dict(train=train, dev=dev, candidates=sorted(train_gold | dev_gold),
                protocol="covered-full-native-lag2", source_sha=sha(source),
                original_vocab_sha=VOCAB, train_sha=TRAIN, dev_sha=DEV)
    t, dg, dl, identity, charset = model_for(meta, root/"runtime")
    meta.update(identity=identity, charset=charset)
    m=t.model
    state = torch.get_rng_state().clone()
    m.eval()
    with torch.no_grad():
        raw=torch.cat([m.score_words(x,n,"lag2").log_probs.rename(None) for x,n in zip(dg.split(8),dl.split(8))]).numpy()
    valid=np.isfinite(raw)
    cols=[{i for i, group in enumerate(identity["greek_aliases"]) if set(group)&set(labels["dev"][w])} for w in dev]
    assert all(cols) and all(any(valid[i,j] for j in c) for i,c in enumerate(cols))
    oracle=np.full(raw.shape,np.inf)
    for i,c in enumerate(cols):
        for j in c:
            if valid[i,j]: oracle[i,j]=0
    f,_=solve_global_flow(oracle,92,random.Random(SEED))
    assert f.sum()==92
    torch.set_rng_state(state)
    m.train()
    # Persist the exact pre-update trainer state before any optimizer mutation.
    bundle=dict(meta=meta, state=t.state_dict(), reach=92, oracle=92,
                rng_protocol="portable-inverted-bernoulli-v1",
                run_id=os.environ.get("GITHUB_RUN_ID","local"),
                attempt=os.environ.get("GITHUB_RUN_ATTEMPT","1"), step=0)
    save(bundle,root/"init.pt")
    captured={}
    states=[]
    original_score=t._score
    original_words=m.score_words
    plan_seconds=0.0

    def record_words(x,n,lag):
        nonlocal plan_seconds
        start=time.perf_counter()
        before=torch.get_rng_state().clone()
        if not states: states.append(before)
        else: assert torch.equal(before,states[-1]), "RNG between reference blocks"
        plan_seconds+=time.perf_counter()-start
        result=original_words(x,n,lag)
        start=time.perf_counter()
        states.append(torch.get_rng_state().clone())
        plan_seconds+=time.perf_counter()-start
        return result

    def traced():
        start=time.perf_counter()
        m.score_words=record_words
        try:
            logs,penalty=original_score()
        finally:
            m.score_words=original_words
        assert len(states)==len(chunks(t))+1
        captured.update(logs=tensor(logs),penalty=tensor(penalty),score_seconds=time.perf_counter()-start)
        return logs,penalty

    replay_index=0
    def verify_replay(x,n,lag):
        nonlocal replay_index
        assert torch.equal(torch.get_rng_state(),states[replay_index]), ("reference replay before",replay_index)
        result=original_words(x,n,lag)
        assert torch.equal(torch.get_rng_state(),states[replay_index+1]), ("reference replay after",replay_index)
        replay_index+=1
        return result

    # Reference trainer performs its own score and gradient replay.
    def traced_and_verify():
        result=traced()
        m.score_words=verify_replay
        return result

    t._score=traced_and_verify
    start=time.perf_counter()
    try:
        t._update()
    finally:
        m.score_words=original_words
    seconds=time.perf_counter()-start
    assert replay_index==len(chunks(t))
    assert t.updates==1 and torch.equal(torch.get_rng_state(),states[-1])
    assert not t.pending_batches
    bundle=load(root/"init.pt")
    bundle.update(rng=states,plan_seconds=plan_seconds)
    save(bundle,root/"init.pt")
    # Match the original trainer checkpoint, including Adam, RNG and flow.
    save(dict(state=t.state_dict(),clipped=[tensor(p.grad) if p.grad is not None else None for p in m.parameters()],
              init_sha=sha(root/"init.pt"),seconds=seconds,rss=rss(),**captured),root/"reference.pt")
    (root/"start.json").write_text(json.dumps(dict(start=time.time(),plan_seconds=plan_seconds)))
    print("PILOT_REFERENCE",json.dumps(dict(train=735,dev=92,reachable=92,candidates=len(meta["candidates"]),
          ipa=len(identity["ipa_forms"]),blocks=len(states)-1,seconds=seconds,score_seconds=captured["score_seconds"],
          plan_seconds=plan_seconds,rss_mib=rss())),flush=True)

def identity_gate(b, root):
    assert b["step"]==0
    assert b["rng_protocol"]=="portable-inverted-bernoulli-v1"
    assert b["run_id"]==os.environ.get("PILOT_REPLAY_RUN",os.environ.get("GITHUB_RUN_ID","local"))
    assert b["attempt"]==os.environ.get("PILOT_REPLAY_ATTEMPT",os.environ.get("GITHUB_RUN_ATTEMPT","1"))
    return sha(root/"init.pt")

def bounds(count, rank, total):
    assert 1 <= count <= 20 and 0 <= rank < count
    return range(total*rank//count,total*(rank+1)//count)

def worker(mode, root, out, count, rank):
    b=load(root/"init.pt")
    digest=identity_gate(b,root)
    t,*_=model_for(b["meta"],out/"runtime")
    t.load_state_dict(b["state"])
    t.model.train()
    blocks=chunks(t)
    idx=list(bounds(count,rank,len(blocks)))
    assert idx
    objective_sha = None
    if mode=="backward":
        objective_sha = sha(root/"objective.pt")
        v=load(root/"objective.pt")
        assert v["init_sha"]==digest and v["count"]==count and v["step"]==0
    started=time.perf_counter()
    payload=[]
    for i in idx:
        x,n=blocks[i]
        torch.set_rng_state(b["rng"][i])
        if mode=="score":
            with torch.no_grad():
                r=t.model.score_words(x,n,"lag2")
            payload.append((i,tensor(r.log_probs),tensor(r.source_penalties)))
        else:
            t.optimizer.zero_grad(set_to_none=True)
            r=t.model.score_words(x,n,"lag2")
            torch.autograd.backward((r.log_probs,r.source_penalties.sum()),
                                   (v["gradient"][8*i:8*i+len(n)],v["penalty_gradient"]))
            payload.append((i,[tensor(p.grad) if p.grad is not None else None for p in t.model.parameters()]))
        actual=torch.get_rng_state()
        assert torch.equal(actual,b["rng"][i+1]), ("RNG",mode,rank,i,hashlib.sha256(actual.numpy().tobytes()).hexdigest(),hashlib.sha256(b["rng"][i+1].numpy().tobytes()).hexdigest())
    host = None
    if os.environ.get("PILOT_MULTIHOST") == "1":
        from host_gate import boot_id
        host = boot_id()
    save(dict(step=0,init_sha=digest,count=count,rank=rank,mode=mode,items=payload,host=host,
              objective_sha=objective_sha, pid=os.getpid(),
              seconds=time.perf_counter()-started,rss=rss()),out/"part.pt")
    print("PILOT_PART",mode,rank,count,len(idx),time.perf_counter()-started,rss(),flush=True)

def collect(root, mode, count):
    b=load(root/"init.pt")
    digest=identity_gate(b,root)
    entries=[]
    times=[]
    memories=[]
    objective_sha = sha(root/"objective.pt") if mode == "backward" else None
    bound_replay = mode == "backward" and os.environ.get("PILOT_REQUIRE_OBJECTIVE_BINDING") == "1"
    worker_pids = set()
    hosts = None
    if os.environ.get("PILOT_MULTIHOST") == "1":
        from host_gate import verify
        hosts = verify(root, b["run_id"], b["attempt"], os.environ["GITHUB_SHA"])
    for rank in range(count):
        p=load(root/f"{mode}-{rank}"/"part.pt")
        assert (p["init_sha"],p["step"],p["mode"],p["count"],p["rank"])==(digest,0,mode,count,rank)
        if bound_replay or p.get("objective_sha") is not None:
            assert p["objective_sha"] == objective_sha, ("objective digest", rank)
        if hosts is not None:
            assert p["host"] == hosts[rank], ("runner provenance", mode, rank)
        if bound_replay and hosts is None:
            assert p["pid"] != os.getpid() and p["pid"] not in worker_pids
            worker_pids.add(p["pid"])
        assert [x[0] for x in p["items"]]==list(bounds(count,rank,len(b["rng"])-1))
        entries.extend(p["items"])
        times.append(p["seconds"])
        memories.append(p["rss"])
    assert [e[0] for e in entries]==list(range(len(b["rng"])-1))
    if bound_replay:
        print("PILOT_BOUND_VJP", json.dumps(dict(processes=sorted(worker_pids),
              hosts=hosts, blocks=len(entries), objective_sha256=objective_sha)), flush=True)
    return b,entries,times,memories,digest

def objective(root,count):
    b,parts,times,mem,digest=collect(root,"score",count)
    start=time.perf_counter()
    logs=torch.cat([p[1] for p in parts]).requires_grad_()
    penalty=torch.cat([p[2] for p in parts]).sum().requires_grad_()
    reference=load(root/"reference.pt")
    assert torch.equal(torch.isfinite(logs),torch.isfinite(reference["logs"]))
    check(logs,reference["logs"],"scores");check(penalty,reference["penalty"],"penalty")
    flow=torch.from_numpy(b["state"]["flow"]).to(logs)
    loss,nll,reg=flow_objective(logs,flow,penalty)
    grad,pg=torch.autograd.grad(loss,(logs,penalty))
    assert torch.isfinite(grad).all() and torch.isfinite(pg).all()
    save(dict(step=0,count=count,init_sha=digest,gradient=grad,penalty_gradient=pg,
              loss=float(loss),nll=float(nll),reg=float(reg),score_seconds=times,
              score_rss=mem,aggregate_seconds=time.perf_counter()-start),root/"objective.pt")

def serial_adam_control(root,out):
    b=load(root/"init.pt")
    digest=identity_gate(b,root)
    ref=load(root/"reference.pt")
    assert ref["init_sha"]==digest
    t,*_=model_for(b["meta"],out/"control_runtime")
    t.load_state_dict(b["state"])
    params=list(t.model.parameters())
    assert len(params)==len(ref["clipped"])
    for param,g in zip(params,ref["clipped"]):
        param.grad=None if g is None else g.clone()
    t.optimizer.step()
    save(dict(init_sha=digest,model=t.model.state_dict(),
              optimizer=t.optimizer.state_dict()),out/"control.pt")
    print("PILOT_ISOLATED_ADAM_CONTROL_COMPLETE",flush=True)

def finalize(root,count,out):
    b,parts,times,mem,digest=collect(root,"backward",count)
    v=load(root/"objective.pt")
    ref=load(root/"reference.pt")
    assert v["init_sha"]==digest and ref["init_sha"]==digest and v["count"]==count
    t,*_=model_for(b["meta"],out/"runtime")
    t.load_state_dict(b["state"])
    start=time.perf_counter()
    t.optimizer.zero_grad(set_to_none=True)
    for _,grads in parts:
        for p,g in zip(t.model.parameters(),grads):
            if g is not None:
                if p.grad is None: p.grad=g.clone()
                else: p.grad.add_(g)
    torch.nn.utils.clip_grad_norm_(t.model.parameters(),5.,error_if_nonfinite=True)
    gradient_failures=[]
    for (name,p),g in zip(t.model.named_parameters(),ref["clipped"]):
        if g is None: assert p.grad is None
        else: check(p.grad,g,"clipped_gradient."+name,gradient_failures)
    # Same-coordinator Adam control: isolate cross-host optimizer arithmetic
    # from sensitivity to distributed gradients. Never substitute these serial
    # gradients for the actual distributed update.
    # The legacy model factory registers global arguments, so construct
    # the independent serial-gradient control in a fresh Python process.
    subprocess.run([sys.executable,str(Path(__file__).resolve()),"control",
                    "--root",str(root.resolve()),"--out",str(out.resolve())],check=True)
    control=load(out/"control.pt")
    assert control["init_sha"]==digest
    control_failures=[]
    check(control["model"],ref["state"]["model"],"control.model",control_failures)
    check(control["optimizer"],ref["state"]["optimizer"],"control.optimizer",control_failures)
    t.optimizer.step()
    local_failures=[]
    check(t.model.state_dict(),control["model"],"distributed_vs_local_adam.model",local_failures)
    check(t.optimizer.state_dict(),control["optimizer"],"distributed_vs_local_adam.optimizer",local_failures)
    t.updates=1
    t.epochs_done=1
    torch.set_rng_state(b["rng"][-1])
    state_failures=[]
    check(t.state_dict(),ref["state"],"distributed_vs_serial",state_failures)
    out.mkdir(parents=True,exist_ok=True)
    started=json.loads((root/"start.json").read_text())["start"]
    multihost=os.environ.get("PILOT_MULTIHOST") == "1"
    replay=bool(os.environ.get("PILOT_REPLAY_RUN")) or multihost
    bound_replay=os.environ.get("PILOT_REQUIRE_OBJECTIVE_BINDING") == "1"
    wall=None if replay else time.time()-started+b["plan_seconds"]
    reduce=time.perf_counter()-start
    compute=b["plan_seconds"]+max(v["score_seconds"])+v["aggregate_seconds"]+max(times)+reduce
    failures=gradient_failures+control_failures+local_failures+state_failures
    report=dict(verified_updates=0 if failures else 1,train=735,dev=92,reach=92,workers=count,atol=ATOL,rtol=RTOL,
      serial_seconds=ref["seconds"],serial_score_seconds=ref["score_seconds"],serial_rss_mib=ref["rss"],
      distributed_wall_seconds=wall,distributed_compute_lower_bound_seconds=None if bound_replay else compute,
      distributed_overhead_seconds=None if replay else wall-compute,distributed_worker_max_rss_mib=max(v["score_rss"]+mem),
      speedup_wall=None if replay else ref["seconds"]/wall,score_workers_seconds=v["score_seconds"],backward_workers_seconds=times,
      hypothetical_3000_hours=None if replay else 3000*wall/3600,checkpoint_sha256=None,
      replay_only=replay,source_run=b["run_id"],source_attempt=b["attempt"],
      init_sha256=digest, objective_sha256=sha(root/"objective.pt"),
      distinct_backward_processes_required=bound_replay, multihost=multihost,
      gradient_failures=gradient_failures,control_failures=control_failures,
      local_adam_failures=local_failures,state_failures=state_failures,
      mkldnn_enabled=torch.backends.mkldnn.enabled,deterministic=torch.are_deterministic_algorithms_enabled(),
      rng_protocol=b["rng_protocol"],
      scope="one M update against a single-runner reference with portable dropout; original native RNG trajectory, historical trainer/solver integration and full E/M resume not yet validated")
    if not failures:
        save(dict(meta=b["meta"],trainer=t.state_dict(),previous_sha=digest,step=1),out/"checkpoint.pt")
        report["checkpoint_sha256"]=sha(out/"checkpoint.pt")
    (out/"report.json").write_text(json.dumps(report,indent=2)+"\n")
    print("PILOT_EQUIVALENCE_FAIL" if failures else "PILOT_EQUIVALENCE_PASS",json.dumps(report),flush=True)
    assert not failures,"Numerical gate failed; report contains exact discrepancies"

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=("initial","score","objective","backward","control","finalize"))
    p.add_argument("--root",type=Path,default=Path("exchange"))
    p.add_argument("--out",type=Path,default=Path("result"))
    p.add_argument("--source",type=Path)
    p.add_argument("--count",type=int,default=4)
    p.add_argument("--rank",type=int,default=0)
    a=p.parse_args()
    a.root.mkdir(parents=True,exist_ok=True)
    comparison_selftest()
    if a.phase=="initial": initial(a.source,a.root)
    elif a.phase in ("score","backward"): worker(a.phase,a.root,a.out,a.count,a.rank)
    elif a.phase=="objective": objective(a.root,a.count)
    elif a.phase=="control": serial_adam_control(a.root,a.out)
    else: finalize(a.root,a.count,a.out)
