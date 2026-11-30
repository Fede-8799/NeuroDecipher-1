"""Independent float32 CPU inference for frozen one-layer checkpoints. No training or flow solve."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.special import expit, log_softmax, softmax
from scipy.stats import spearmanr

from corpus_probe import charsets, parse
from frozen_checkpoint import read


def embed(words, symbols):
    cid = {c:i+4 for i,c in enumerate(symbols)}
    lengths = np.array([len(w)+1 for w in words])
    ids = np.zeros((len(words), max(lengths)), dtype=int)
    for i,w in enumerate(words):
        ids[i,:lengths[i]] = [cid[c] for c in w]+[2]
    return ids, lengths


def lstm(x, h, c, w, prefix, suffix):
    def param(name):
        return w[prefix+name+suffix]
    a = x @ param('weight_ih').T + param('bias_ih') + h @ param('weight_hh').T + param('bias_hh')
    i, f, g, o = np.split(a, 4, axis=-1)
    c = expit(f)*c + expit(i)*np.tanh(g)
    return expit(o)*np.tanh(c), c


def encode(emb, mask, w):
    n, t, d = emb.shape
    states = []
    outputs = []
    for suffix, steps in [('_l0', range(t)), ('_l0_reverse', reversed(range(t)))]:
        h = np.zeros((n,d),'float32')
        c = np.zeros_like(h)
        out = np.zeros_like(emb)
        for j in steps:
            hn, cn = lstm(emb[:,j],h,c,w,'encoder.',suffix)
            h = np.where(mask[:,j,None], hn, h)
            c = np.where(mask[:,j,None], cn, c)
            out[:,j] = np.where(mask[:,j,None], h, 0)
        states.append((h,c))
        outputs.append(out)
    return np.concatenate(outputs,-1), states[0][0]+states[1][0], states[0][1]+states[1][1]


def score_batch(ids, xlens, yids, ylens, ex, ey, w):
    emb = ex[ids]
    mask = np.arange(ids.shape[1])<xlens[:,None]
    hs,h,c = encode(emb,mask,w)
    wh = hs @ w['attention.Wa']
    carry = np.zeros_like(h)
    yemb = np.broadcast_to(ey[1], h.shape)
    scores = np.zeros((len(ids),len(yids)),dtype='float32')
    diagnostics = []
    for t in range(max(ylens)):
        h,c = lstm(np.concatenate((carry,yemb),-1), h,c,w,'decoder.cells.0.','')
        a = softmax(np.where(mask,(wh*h[:,None,:]).sum(-1),-9999.),axis=-1)
        hidden = np.concatenate(((hs*a[:,:,None]).sum(1),h),-1) @ w['hidden.0.weight'].T + w['hidden.0.bias']
        hidden = np.where(hidden>0, hidden, hidden*.01)
        base = (emb*a[:,:,None]).sum(1)
        gain = np.minimum(1., .2*np.linalg.norm(base,axis=-1)/np.maximum(np.linalg.norm(hidden,axis=-1),1e-12))
        carry = base+hidden*gain[:,None]
        logp = log_softmax(carry @ ey.T, axis=-1)
        scores += logp[:,yids[:,t]]*(ylens>t)
        yemb = np.exp(logp) @ ey
        expected = (a*np.arange(a.shape[1])).sum(1)
        diagnostics.append(expected)
    return scores, np.stack(diagnostics,axis=1)


def inspect(source, artifact):
    cfg, ck, digest = read(artifact)
    data = source/'data/linear_b-greek.names.cog'
    assert hashlib.sha256(data.read_bytes()).hexdigest() == cfg['corpus_sha256']
    sets, gold = charsets(source), parse(data)
    xwords, ywords = ck['rows'], ck['cols']
    assert set(xwords) == set(gold) and set(ywords) == set().union(*gold.values())
    assert len(xwords) == len(set(xwords)) and len(ywords) == len(set(ywords))
    x, xlens = embed(xwords, sets['MinoanCharSet'])
    y, ylens = embed(ywords, sets['ElCharSet'])
    w = ck['model']
    def embeddings(lang):
        return w['char_emb.char_weights.'+lang+'.weight'] @ w['char_emb.char_emb.weight']
    ex, ey = embeddings('linear_b'), embeddings('greek')
    forward = [score_batch(x[i:i+96], xlens[i:i+96], y, ylens, ex, ey, w) for i in range(0,len(x),96)]
    scores, means = [np.concatenate(v) for v in zip(*forward)]
    assert np.isfinite(scores).all()
    idx = [i for i,w in enumerate(xwords) if gold[w]]
    yi = {word:i for i,word in enumerate(ywords)}
    allowed = [[yi[v] for v in gold[xwords[i]]] for i in idx]
    def ranks(sc):
        return np.array([1+np.count_nonzero(sc[i] > sc[i,a].max()) for i,a in zip(idx,allowed)])
    rank = ranks(scores)
    preds = scores[idx].argmax(1)
    hits = sum(int(p in a) for p,a in zip(preds,allowed))
    freq = Counter(ywords[j] for j in preds)
    # Fixed-seed counterfactual: permute source rows within length on eligible side.
    # Report the average over a predeclared ensemble, never select a permutation.
    rng = np.random.default_rng(8799)
    perm_mrr = []
    for trial in range(100):
        perm = np.arange(len(xwords))
        for length in np.unique(xlens[idx]):
            group = np.array(idx)[xlens[idx]==length]
            perm[group] = rng.permutation(group)
        perm_mrr.append(np.mean(1./ranks(scores[perm])))
    flow = ck['flow']
    floor = flow.min()
    selected = flow > floor+1.e-6
    learned_edges = np.argwhere(selected)
    py = softmax(scores[idx], axis=1)  # conditional on the observed lexicon, for this diagnostic only.
    meanpy = py.mean(0)
    relative = np.sum(py*np.log(np.maximum(py,1e-30)/np.maximum(meanpy,1e-30)),axis=1)
    rank_size = len(ywords)
    return dict(alignment=cfg['alignment'], steps=ck['steps'], epoch=ck['steps']-ck['steps']//151,
                artifact=artifact.name, sha256=digest,
                model_mle_hits=hits, eligible=len(idx), distinct_top1=len(freq), most_common=freq.most_common(5),
                median_gold_rank=float(np.median(rank)), candidates=rank_size, gold_top10=int((rank<=10).sum()),
                mrr=float(np.mean(1./rank)), length_permuted_mrr_mean=float(np.mean(perm_mrr)),
                length_permuted_mrr_range=[min(perm_mrr),max(perm_mrr)],
                score_mean_word_length_spearman=float(spearmanr(scores[idx].mean(0),ylens).statistic),
                conditional_lexicon_js_nats=float(relative.mean()),
                eligible_source_length_classes=len(set(xlens[idx])),
                mean_last_endpoint_fraction=float(np.mean(means[:,-1]/(xlens-1))),
                mean_first_fraction=float(np.mean(means[:,0]/(xlens-1))),
                flow_shape=flow.shape, flow_mass=float(flow.sum(dtype=np.float64)), flow_floor=float(floor),
                elevated_edges=len(learned_edges),
                cognate_elevated_edges=sum(ywords[j] in gold[xwords[i]] for i,j in learned_edges))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('artifacts',type=Path,nargs='+')
    args = p.parse_args()
    print(json.dumps([inspect(args.source, path) for path in args.artifacts], indent=2, ensure_ascii=False))
