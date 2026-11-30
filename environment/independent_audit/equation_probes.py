"""Algebraic controls on explicit small arrays. Does not train a model."""
import json
import numpy as np
from scipy.special import logsumexp


def penalty(p, length, lag):
    p = np.asarray(p, dtype=float)
    previous = np.r_[np.full(lag,-1.), p][:len(p)]
    error = (p-previous-1)**2
    weights = np.clip(length-1-previous,0,1)
    return dict(raw_interior=float(error[lag:].sum()), wrapper=float((error*weights).sum()),
                left_boundary=float((error*weights)[:lag].sum()),
                removed_interior=float((error*(1-weights))[lag:].sum()))


def nll(logprob, flow):
    col = flow.sum(axis=0)
    return -np.dot(col,logsumexp(logprob+np.log(flow+1e-8),axis=0))/col.sum()


def run():
    paths = dict(ideal=[0,0,1,1,2,2], terminal_plateau=[0,0,1,1,2,2,2,2],
                 fuzzy=[.2,.6,1.15,1.65,1.95,2.,2.,2.])
    alignment = {name:{'lag1':penalty(p,3,1),'lag2':penalty(p,3,2)} for name,p in paths.items()}
    assert alignment['ideal']['lag2']['wrapper']==0 and alignment['ideal']['lag1']['wrapper']>0
    assert alignment['terminal_plateau']['lag2']['raw_interior']==2 and alignment['terminal_plateau']['lag2']['wrapper']==0
    p = np.array([.2,.6])
    assert np.isclose(penalty(p,3,2)['left_boundary'],np.sum(p*p))
    probs = np.array([[.77,.08],[.09,.74],[.15,.25]])
    uniform = np.full_like(probs, 1/3)
    informed = np.array([[.9,.1],[.1,.8],[.001,.1]])
    ll = np.log(probs)
    objectives = {key:[nll(ll, f), nll(ll[[1,0,2]], f)] for key,f in [('uniform_flow',uniform),('asymmetric_flow',informed)]}
    assert np.isclose(*objectives['uniform_flow'])
    assert not np.isclose(*objectives['asymmetric_flow'])
    # A spurious zero-flow prediction is possible with unfiltered row argmax.
    f = np.array([[0,1],[0,0]])
    target = np.array([1,0])
    upstream_hits = int((f.argmax(axis=1)==target).sum())
    selected_hits = int(((f.argmax(axis=1)==target)&(f.max(axis=1)>0)).sum())
    assert (upstream_hits,selected_hits)==(2,1)
    # Source-independent probabilities for a two-word toy vocab with EOW.
    # Independent-marginal mixture in decoder vs conditioning on previous emitted character.
    return dict(alignment=alignment,nll_after_source_swap=objectives,
                evaluator_partial_demand=dict(upstream_hits=upstream_hits,positive_flow_hits=selected_hits),
                names_uniform_flow_per_edge=455/(919*605),
                names_uniform_batch_masses=[455*n/605 for n in [500,105]],
                fixed_regularizer_per_batch_ratio=500/105,
                temperature_example=dict(raw=[.6,.4],alpha10=(np.array([.6,.4])**10/(.6**10+.4**10)).tolist()))


if __name__=='__main__':
    print(json.dumps(run(),indent=2))
