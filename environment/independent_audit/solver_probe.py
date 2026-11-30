"""Synthetic problems with known optima, solved by the shipped OR-Tools binary."""
import argparse
import json
from pathlib import Path
import numpy as np
from native_flow import Graph, native_call, upstream_solver


def probe(source,header,lib):
    native=native_call(header,lib)
    solve=upstream_solver(source,native)
    # All three row-wise top-2 lists exclude a different expensive alternative.
    # Their union includes all targets, letting the released code use an extra arc.
    c=np.array([[0,1,2],[0,100,200],[0,1000,500]],dtype=float)
    flow,cost=solve(c,3,n_similar=2,capacity=1)
    strict=Graph(native)
    for i in range(3):
        strict.AddArcWithCapacityAndUnitCost(0,2+i,1,0)
        strict.AddArcWithCapacityAndUnitCost(5+i,1,1,0)
        for j in np.argsort(c[i])[:2]:
            strict.AddArcWithCapacityAndUnitCost(2+i,5+j,1,int(100*c[i,j]))
    strict.SetNodeSupply(0,3)
    strict.SetNodeSupply(1,-3)
    assert strict.Solve()==strict.OPTIMAL
    assert strict.OptimalCost()==50100 and cost==10200
    assert np.all(flow.sum(0)==1) and np.all(flow.sum(1)==1)
    assert list(flow.argmax(1))==[2,1,0]

    # Check sign, row/column orientation, partial demand, capacity and scaled cost.
    partial,cost2=solve(np.array([[9,.4,9],[.2,9,9],[9,9,3]]),2,n_similar=None,capacity=1)
    assert partial.sum()==2 and partial[0,1]==partial[1,0]==1 and cost2==60
    # A true-cost unique optimum can become tied in integer units.
    fine=np.array([[.109,.101],[.101,.109]])
    tied,cost3=solve(fine,2,n_similar=None,capacity=1)
    assert cost3==20 and np.all((fine*100).astype(int)==10)
    return dict(union_cost=cost,strict_row_cost=strict.OptimalCost(),integer_scale=100,
                selected_cols_per_row=flow.argmax(1).tolist(),strict_arcs=6,union_arcs=9,
                partial_flow=partial.tolist(),partial_cost=cost2,quantized_assignment=tied.tolist(),
                distinct_unquantized_totals=[.202,.218],tied_integer_totals=[20,20],
                native_library_sha256=__import__('native_flow').LIB_SHA)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['source','header','library']: p.add_argument(k,type=Path)
    a=p.parse_args()
    print(json.dumps(probe(a.source,a.header,a.library),indent=2))
