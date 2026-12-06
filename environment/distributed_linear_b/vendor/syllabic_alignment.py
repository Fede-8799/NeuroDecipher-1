"""Experimental 2019 lag-2 positional prior in the 2021 TACL model.

The positional attention is induced by native substitution scores, not by the
2019 seq2seq decoder. No transliteration, lexical labels or gold are used.
The native segmentation model and training objective are retained.
"""
import torch

def lag_penalty(positions, lengths, lag=2):
    """Sum squared lagged displacement, excluding padded and undefined terms."""
    delta = positions[..., lag:] - positions[..., :-lag] - 1.
    valid = torch.arange(lag, positions.shape[-1], device=positions.device)[None, :] < lengths[:, None]
    return (delta.square() * valid[:, None, :]).sum(-1)

def expected_positions(sub, glyphs, lengths):
    """P(source position | known unit, candidate span), from native costs.
    sub: [vocab, known_position, glyph_id]; glyphs: [span, source_position].
    """
    mask = torch.arange(glyphs.shape[1], device=glyphs.device)[None, :] < lengths[:, None]
    # dev_misc's named-tensor any wrapper mishandles negative reduction axes.
    # Positive axis is explicit for the [span, source_position] mask.
    assert bool(mask.any(dim=1).all())
    coords = torch.arange(glyphs.shape[1], device=sub.device, dtype=sub.dtype)
    # Process known positions independently to avoid one huge temporary tensor.
    positions = []
    for t in range(sub.shape[1]):
        logits = -sub[:, t, glyphs]
        probs = logits.masked_fill(~mask[None, :, :], float("-inf")).softmax(-1)
        positions.append((probs * coords).sum(-1))
    return torch.stack(positions, dim=-1)

def install(mode, weight=0.5):
    """Opt-in only. Mode lag2 keeps native DP; lag2_reverse adds 2 known -> 1 lost.
    Pair transitions reuse native emission costs; this is an explicit ablation,
    not a claim to reproduce the 2019 attention model or minimum-cost flow.
    """
    from xib.model.extract_model import ExtractModelV2, Matches, DELETE_ID
    from dev_misc import g
    if mode not in ("lag2", "lag2_reverse"):
        raise ValueError(mode)
    original = ExtractModelV2._get_matches
    if getattr(original, "_syllabic", False):
        raise RuntimeError("Syllabic hook installed twice")

    def reverse_matches(self, costs, spans, vocab_lengths):
        sub, ins = costs.sub.rename(None), costs.ins.rename(None)
        ids = spans.unit_id_seqs.rename(None)
        lengths = spans.lengths.rename(None)
        vl = vocab_lengths.rename(None)
        nk, mkl, _ = sub.shape
        nl, mll = ids.shape[0], int(lengths.max().item())
        z = sub.new_zeros((nk, nl))
        fs = {(0, 0): z}
        for i in range(1, mkl + 1):
            fs[i, 0] = fs[i-1, 0] + sub[:, i-1, DELETE_ID, None]
        band = g.alignment_band
        for i in range(1, mkl+1):
            for j in range(1, mll+1):
                if min(abs(i-j), abs(i-2*j)) > band:
                    continue
                edges = []
                if (i-1,j) in fs:
                    edges.append(fs[i-1,j] + sub[:,i-1,DELETE_ID,None])
                if (i-1,j-1) in fs:
                    edges.append(fs[i-1,j-1] + sub[:,i-1,ids[:,j-1]])
                if (i-1,j-2) in fs and j >= 2:
                    edges.append(fs[i-1,j-2] + sub[:,i-1,ids[:,j-2]] + ins[:,i-1,ids[:,j-1]])
                if i >= 2 and (i-2,j-1) in fs:
                    edges.append(fs[i-2,j-1] + sub[:,i-2,ids[:,j-1]] + sub[:,i-1,ids[:,j-1]])
                if edges:
                    vals = torch.stack(edges, dim=-1)
                    fs[i,j] = (vals * torch.nn.functional.softmin(vals,dim=-1)).sum(-1) if g.use_softmin else vals.min(-1)[0]
        unreachable = z.new_full(z.shape,9999.9)
        f = torch.stack([fs.get((i,j),unreachable) for i in range(mkl+1) for j in range(mll+1)]).view(mkl+1,mll+1,nk,nl)
        nll = f[vl[:,None],lengths[None,:],torch.arange(nk,device=sub.device)[:,None],torch.arange(nl,device=sub.device)[None,:]]
        return Matches(-nll.rename("vocab","viable"), f.rename("known_pos","lost_pos","vocab","viable"))

    def matcher(self, costs, spans, vocab_lengths):
        result = reverse_matches(self,costs,spans,vocab_lengths) if mode == "lag2_reverse" else original(self,costs,spans,vocab_lengths)
        pos = expected_positions(costs.sub.rename(None), spans.unit_id_seqs.rename(None), spans.lengths.rename(None))
        penalty = lag_penalty(pos, vocab_lengths.rename(None), lag=2)
        ll = result.ll.rename(None)
        adjusted = torch.where(ll > -9999., ll - weight*penalty, ll)
        result.ll = adjusted.rename("vocab","viable")
        return result
    matcher._syllabic = True
    ExtractModelV2._get_matches = matcher

def self_test():
    a = torch.tensor([[[0.,0.,1.,1.,2.,2.]]], requires_grad=True)
    b = torch.tensor([[[0.,1.,2.,3.,4.,5.]]])
    lengths = torch.tensor([6])
    assert lag_penalty(a,lengths).item() == 0.
    assert lag_penalty(b,lengths).item() == 4.
    assert lag_penalty(b,lengths,lag=1).item() == 0.
    assert lag_penalty(b,torch.tensor([2])).item() == 0.
    p = torch.tensor([[[0.,0.,1.,1.,2.,3.]]],requires_grad=True)
    lag_penalty(p,lengths).sum().backward()
    assert torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
    costs = torch.tensor([[[0.,4.,8.],[8.,4.,0.]]],requires_grad=True)
    positions = expected_positions(costs,torch.tensor([[0,1,2],[2,1,0]]),torch.tensor([3,2]))
    assert positions.shape == (1,2,2) and positions[0,0,0] < positions[0,0,1]
    positions.sum().backward()
    assert torch.isfinite(costs.grad).all()
    # Check a non-square, multi-span mask as used by real batches.
    c = torch.randn(3, 5, 8, requires_grad=True)
    glyphs = torch.tensor([[0,1,2,3],[4,5,0,0],[7,6,5,4]])
    lens = torch.tensor([4,2,3])
    p = expected_positions(c,glyphs,lens)
    assert p.shape == (3,3,5) and torch.isfinite(p).all()
    lag_penalty(p,torch.tensor([5,4,3])).sum().backward()
    assert torch.isfinite(c.grad).all()
    print("SYLLABIC_POSITION_GATE_PASS")

if __name__ == "__main__":
    self_test()
    from dev_misc.devlib.named_tensor import patch_named_tensors
    patch_named_tensors()
    self_test()
    print("PATCHED_NAMED_TENSOR_GATE_PASS")
