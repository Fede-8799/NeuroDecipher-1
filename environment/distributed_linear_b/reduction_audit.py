"""Replay only the reduction/Adam audit using authenticated historical VJPs.
No tolerance changes, no substitution of serial gradients for a distributed update.
The preceding multihost workflow did not publish reference.pt, so recompute one
independent serial reference from the exact saved initializer, not four workers.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pilot as p
import numpy as np
import torch

SOURCE="47812558585"
COMMIT="6e0159e7cb138faf220458855dc0f8e3bce0b065"
INIT="ba94298cd18b89c9cf55a892d2423f3723f2c7c8bd6018306ad2ed001ca316ea"
OBJECTIVE="4f52882118b3668b970cd2753f0ad4dba0b7bf1ec86c47b6b5dc60628cc8128b"
ROOT=Path("exchange")
OUT=Path("result")
METHODS=("sequential_fp32","sequential_fp64","kahan_fp32","pairwise_fp32")

def authenticate():
    assert p.sha(ROOT/"init.pt")==INIT
    assert p.sha(ROOT/"objective.pt")==OBJECTIVE
    b=p.load(ROOT/"init.pt")
    assert p.identity_gate(b,ROOT)==INIT
    assert b["run_id"]==SOURCE and b["attempt"]=="1"
    return b

def numeric_stats(a,b):
    x=p.tensor(a).numpy().astype(np.float64)
    y=p.tensor(b).numpy().astype(np.float64)
    assert np.isfinite(x).all() and np.isfinite(y).all()
    d=np.abs(x-y)
    return dict(max_abs=float(d.max()) if d.size else 0.,
                rms=float(np.sqrt(np.mean(d*d))) if d.size else 0.,
                unequal=int(np.count_nonzero(x!=y)),
                sign_changes=int(np.count_nonzero(np.sign(x)!=np.sign(y))),
                near_zero_ref=int(np.count_nonzero(np.abs(y)<1e-8)))

def serial():
    b=authenticate()
    t,*_=p.model_for(b["meta"],OUT/"serial_runtime")
    t.load_state_dict(b["state"])
    assert torch.equal(torch.get_rng_state(),b["rng"][0])
    captured={}
    original=t._score
    def trace():
        logs,penalty=original()
        captured.update(logs=p.tensor(logs),penalty=p.tensor(penalty))
        return logs,penalty
    t._score=trace
    t._update()
    assert t.updates==1 and t.epochs_done==1
    assert torch.equal(torch.get_rng_state(),b["rng"][-1])
    logs=captured["logs"].requires_grad_()
    penalty=captured["penalty"].requires_grad_()
    loss,_,_=p.flow_objective(logs,torch.from_numpy(b["state"]["flow"]).to(logs),penalty)
    grad,pg=torch.autograd.grad(loss,(logs,penalty))
    p.save(dict(state=t.state_dict(),clipped=[p.tensor(x.grad) if x.grad is not None else None for x in t.model.parameters()],
                init_sha=INIT,objective_gradient=p.tensor(grad),penalty_gradient=p.tensor(pg),
                logs=p.tensor(logs),penalty=p.tensor(penalty)),ROOT/"reference.pt")
    print("REPLAY_SERIAL_REFERENCE_COMPLETE",flush=True)

def pairwise(xs):
    if len(xs)==1: return xs[0].clone()
    mid=len(xs)//2
    return pairwise(xs[:mid])+pairwise(xs[mid:])

def reduce_values(xs,method):
    if not xs: return None
    if method=="pairwise_fp32": return pairwise(xs)
    if method=="sequential_fp64":
        a=xs[0].double()
        for x in xs[1:]: a.add_(x.double())
        return a.to(xs[0].dtype)
    a=xs[0].clone()
    if method=="sequential_fp32":
        for x in xs[1:]: a.add_(x)
        return a
    correction=torch.zeros_like(a)
    for x in xs[1:]:
        y=x-correction
        z=a+y
        correction=(z-a)-y
        a=z
    return a

def audit():
    b=authenticate()
    ref=p.load(ROOT/"reference.pt")
    assert ref["init_sha"]==INIT
    # The host records and VJPs must bind to the historical run/attempt/commit.
    # Only the provenance comparison uses the historical SHA; the new run's
    # actual commit is captured separately in the report.
    actual_commit=os.environ["GITHUB_SHA"]
    os.environ["GITHUB_SHA"]=COMMIT
    try:
        _,parts,_,_,_=p.collect(ROOT,"backward",4)
        _,scores,_,_,_=p.collect(ROOT,"score",4)
    finally:
        os.environ["GITHUB_SHA"]=actual_commit
    assert len(parts)==len(scores)==92
    v=p.load(ROOT/"objective.pt")
    score=torch.cat([s[1] for s in scores])
    penalty=torch.cat([s[2] for s in scores]).sum()
    objective_failures=[]
    p.check(score,ref["logs"],"score",objective_failures)
    p.check(penalty,ref["penalty"],"penalty",objective_failures)
    p.check(v["gradient"],ref["objective_gradient"],"objective.gradient",objective_failures)
    p.check(v["penalty_gradient"],ref["penalty_gradient"],"objective.penalty_gradient",objective_failures)
    t,*_=p.model_for(b["meta"],OUT/"runtime")
    t.load_state_dict(b["state"])
    names=list(t.model.named_parameters())
    assert len(names)==len(ref["clipped"]) and all(len(g)==len(names) for _,g in parts)
    results={}
    for method in METHODS:
        t.load_state_dict(b["state"])
        t.optimizer.zero_grad(set_to_none=True)
        for k,(name,param) in enumerate(names):
            xs=[grads[k] for _,grads in parts if grads[k] is not None]
            param.grad=reduce_values(xs,method)
        torch.nn.utils.clip_grad_norm_(t.model.parameters(),5.,error_if_nonfinite=True)
        failures=[]
        stats={}
        for (name,param),g in zip(names,ref["clipped"]):
            p.check(param.grad,g,"gradient."+name,failures)
            if g is not None:
                stats[name]=numeric_stats(param.grad,g)
        t.optimizer.step()
        t.updates=1
        t.epochs_done=1
        torch.set_rng_state(b["rng"][-1])
        state_failures=[]
        p.check(t.state_dict(),ref["state"],"distributed_vs_recomputed_serial",state_failures)
        results[method]=dict(gradient_failures=failures,state_failures=state_failures,gradient_stats=stats,
                             passes_recomputed_reference=not (failures or state_failures or objective_failures))
        print("REDUCTION_METHOD",method,json.dumps(dict(gradient_failures=failures,state_failures=state_failures)),flush=True)
    # Isolate the Adam control from the candidate reductions.
    t.load_state_dict(b["state"])
    t.optimizer.zero_grad(set_to_none=True)
    for (_,param),g in zip(names,ref["clipped"]):
        param.grad=None if g is None else g.clone()
    t.optimizer.step()
    control=[]
    p.check(t.model.state_dict(),ref["state"]["model"],"control.model",control)
    p.check(t.optimizer.state_dict(),ref["state"]["optimizer"],"control.optimizer",control)
    # Compare a fixed block from each historical rank against a local VJP.
    t.load_state_dict(b["state"])
    t.model.train()
    blocks=p.chunks(t)
    sample=[]
    for i in [0,23,46,69]:
        x,n=blocks[i]
        torch.set_rng_state(b["rng"][i])
        t.optimizer.zero_grad(set_to_none=True)
        r=t.model.score_words(x,n,"lag2")
        torch.autograd.backward((r.log_probs,r.source_penalties.sum()),(v["gradient"][8*i:8*i+len(n)],v["penalty_gradient"]))
        assert torch.equal(torch.get_rng_state(),b["rng"][i+1])
        errs=[]
        stat={}
        for (name,param),g in zip(names,parts[i][1]):
            p.check(param.grad,g,"block."+str(i)+"."+name,errs)
            if g is not None: stat[name]=numeric_stats(param.grad,g)
        sample.append(dict(block=i,failures=errs,stats=stat))
        print("LOCAL_BLOCK_COMPARISON",i,json.dumps(errs),flush=True)
    report=dict(source_run=SOURCE,source_commit=COMMIT,audit_commit=actual_commit,init_sha=INIT,objective_sha=OBJECTIVE,
                atol=p.ATOL,rtol=p.RTOL,objective_failures=objective_failures,control_failures=control,
                methods=results,local_blocks=sample,scope="diagnostic replay against recomputed serial reference; no distributed checkpoint authorized",
                original_reference_published=False)
    OUT.mkdir(exist_ok=True)
    (OUT/"reduction-audit.json").write_text(json.dumps(report,indent=2)+"\n")
    print("REDUCTION_AUDIT_COMPLETE",json.dumps({k:v["passes_recomputed_reference"] for k,v in results.items()}),flush=True)
    assert not control,"Adam control no longer matches recomputed serial"

if __name__=="__main__":
    p.comparison_selftest()
    if sys.argv[1]=="serial": serial()
    else: audit()
