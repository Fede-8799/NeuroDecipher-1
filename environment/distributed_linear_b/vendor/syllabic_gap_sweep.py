"""Controlled syllabic gap-cost sweep, preserving the original frozen ablation."""
import argparse
from pathlib import Path
import sys
import numpy as np
import distance_ablation as ab
from linear_b_benchmark import read_json, write_json, sha
from linear_b_long_lag2_10pct import check, freeze as base_freeze, SEED
from frozen_flow.protocol import DEMAND, DEV
from mit2019.flow import distance_matrix as original_distance

WEIGHTS = (0., .25, .5, .75, 1.)
ORIGINAL_GAPS = ab.gaps

def install(weight):
    assert weight in WEIGHTS
    if weight != 1.:
        def scaled(form, arm):
            g = ORIGINAL_GAPS(form, arm)
            return np.where(g == .5, weight, g)
        ab.gaps = scaled
        ab.install("D")
    else:
        ab.install("A")
    print("GAP_WEIGHT",weight,flush=True)

def test(weight):
    forms = [tuple(s) for s in ("a","e","p","b","s","pr","pir","pirs","piris")]
    baseline = original_distance(forms)
    if weight == 1.:
        assert np.allclose(baseline, baseline.T)
    else:
        m=ab.weighted_matrix(forms,"D")
        assert np.isclose(m[5,6],weight/3) and np.isclose(m[6,7],weight/4)
        assert np.all(m <= baseline+1e-12)
    print("GAP_SELFTEST_PASS",weight,flush=True)

def gate(weight, evidence, blind, previous, source):
    check(evidence,blind,previous)
    if not previous:
        assert weight in (0.,.25,.75)
        return
    digest=sha(evidence/"checkpoint.pt")
    if previous==50 and source is not None:
        m=read_json(source/"freeze.json")
        assert (m["cost_arm"],m["step"],m["seed"],m["checkpoint"])==("D" if weight==.5 else "A",50,SEED,digest)
        assert weight in (.5,1.)
    else:
        m=read_json(evidence/"sweep.json")
        assert (m["weight"],m["step"],m["checkpoint"])==(weight,previous,digest)

def finalize(weight,evidence,blind,target,out):
    import torch
    import frozen_flow.decide as decision
    check(evidence,blind,target)
    digest=sha(evidence/"checkpoint.pt")
    state=torch.load(evidence/"checkpoint.pt",map_location="cpu")["trainer"]
    assert [h["use_edit"] for h in state["history"]]==[False]+[True]*(len(state["history"])-1)
    base_freeze(evidence,blind,target,out)
    # Cross-score each frozen model with all five decision weights, without labels.
    raw=np.load(out/"raw.npy",allow_pickle=False)
    axes=read_json(out/"axes.json")
    for w in WEIGHTS:
        if w==1.:
            decision.distance_matrix=original_distance
        else:
            def matrix(forms, w=w):
                old=ab.gaps
                try:
                    ab.gaps=lambda form,arm: np.where(ORIGINAL_GAPS(form,arm)==.5,w,ORIGINAL_GAPS(form,arm))
                    return ab.weighted_matrix(forms,"D")
                finally:
                    ab.gaps=old
            decision.distance_matrix=matrix
        methods,summary=decision.decide(raw,axes,DEMAND,SEED)
        if w==weight:
            assert methods==read_json(out/"predictions.json")
        write_json(out/("decision-"+str(int(w*100))+".json"),methods)
    manifest=read_json(out/"freeze.json")
    manifest.update(weight=weight,sweep_code_sha256=sha(Path(__file__)))
    manifest["files"].update({p.name:sha(p) for p in out.glob("decision-*.json")})
    write_json(out/"freeze.json",manifest)
    write_json(evidence/"sweep.json",dict(weight=weight,step=target,checkpoint=digest))

def score(weight,target,root,labels,out):
    from frozen_flow.score import evaluate
    m=read_json(root/"freeze.json")
    assert (m["weight"],m["step"],m["seed"],m["dev_sha256"])==(weight,target,SEED,DEV)
    assert m["sweep_code_sha256"]==sha(Path(__file__))
    assert all(sha(root/name)==digest for name,digest in m["files"].items())
    assert sha(labels)=="23dd896a0f5ecd7d078caeb2a06dbec238e06ede23b764de7cf26ce0a93047a4"
    gold=read_json(labels)
    results={}
    for w in WEIGHTS:
        r=evaluate(read_json(root/("decision-"+str(int(w*100))+".json")),gold,DEMAND)
        results[str(w)]=r
        print("SWEEP_DEV",weight,target,w,r["full"],r["comparison_on_same_words"],flush=True)
    write_json(out,dict(training_weight=weight,step=target,checkpoint=m["checkpoint"],sample=m["sample"],decisions=results))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("command",choices=("train","test","gate","freeze","score"))
    p.add_argument("--weight",type=float,required=True,choices=WEIGHTS)
    a,rest=p.parse_known_args()
    if a.command=="score":
        score(a.weight,int(rest[0]),*map(Path,rest[1:]))
    elif a.command=="gate":
        gate(a.weight,Path(rest[0]),Path(rest[1]),int(rest[2]),Path(rest[3]) if len(rest)>3 else None)
    else:
        install(a.weight)
        if a.command=="test":
            test(a.weight)
        elif a.command=="train":
            from mit2019.run import main
            sys.argv=[sys.argv[0],*rest]
            main()
        else:
            finalize(a.weight,Path(rest[0]),Path(rest[1]),int(rest[2]),Path(rest[3]))
