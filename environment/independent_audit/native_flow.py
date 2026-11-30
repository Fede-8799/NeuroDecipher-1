"""Use the packaged OR-Tools 9.3 C++ solver from an audit runtime lacking its cp38 binding.

Builds a temporary array-marshalling bridge to the SimpleMinCostFlow public API.
Its class declaration is extracted verbatim from the verified OR-Tools v9.3 header.
The unedited NeuroDecipher min_cost_flow function is loaded separately.
"""
import ast
import ctypes
import hashlib
import itertools
import logging
from pathlib import Path
import random
import subprocess
import tempfile
from types import SimpleNamespace

import numpy as np

HEADER_SHA = 'ff565e7e259ed22ad684dbb2f546a13084fce3f2dfa99f2fff7b301851749d02'
LIB_SHA = '56791c73ff0985369c062f98a40ae7bd900a6ebbda039fe7f74d3b2d3da8c330'

PREAMBLE = '''
#include <cstdint>
#include <vector>
namespace util {template<class N, class A> class ReverseArcStaticGraph;}
namespace operations_research {
using NodeIndex=int32_t;
using ArcIndex=int32_t;
using FlowQuantity=int64_t;
using CostValue=int64_t;
#define DISALLOW_COPY_AND_ASSIGN(T) T(const T&)=delete; T& operator=(const T&)=delete
'''
BRIDGE = '''
} // namespace operations_research
extern "C" int audit_solve(int n, const int64_t* arcs, int m, const int64_t* supplies,
                           int64_t* flow, int64_t* cost) {
    operations_research::SimpleMinCostFlow solver;
    for (int i=0; i<n; ++i) {
        const auto* a = arcs + 4*i;
        solver.AddArcWithCapacityAndUnitCost(a[0],a[1],a[2],a[3]);
    }
    for (int j=0; j<m; ++j) solver.SetNodeSupply(supplies[2*j],supplies[2*j+1]);
    auto status = solver.Solve();
    if (status == solver.OPTIMAL) {
        *cost = solver.OptimalCost();
        for (int i=0; i<n; ++i) flow[i] = solver.Flow(i);
    }
    return status;
}
'''


def native_call(header, lib):
    for path, expected in [(header,HEADER_SHA),(lib,LIB_SHA)]:
        assert hashlib.sha256(path.read_bytes()).hexdigest()==expected, path
    text = header.read_text()
    declaration = text[text.index('class MinCostFlowBase {'):text.index('// Generic MinCostFlow that works')]
    with tempfile.TemporaryDirectory() as td:
        cpp = Path(td)/'bridge.cc'
        obj = Path(td)/'bridge.so'
        cpp.write_text(PREAMBLE+declaration+BRIDGE)
        subprocess.run(['c++','-std=c++17','-O2','-shared','-fPIC',str(cpp),str(lib.resolve()),
                        '-Wl,-rpath,'+str(lib.resolve().parent),'-o',str(obj)],check=True)
        handle = ctypes.CDLL(str(obj))
    fun = handle.audit_solve
    vec = np.ctypeslib.ndpointer(dtype=np.int64, flags='C_CONTIGUOUS')
    fun.argtypes = [ctypes.c_int,vec,ctypes.c_int,vec,vec,vec]
    fun.restype = ctypes.c_int
    return fun


class Graph:
    OPTIMAL=1

    def __init__(self, solve):
        self.native=solve
        self.arcs=[]
        self.supplies=[]

    def AddArcWithCapacityAndUnitCost(self, a,b,cap,cost):
        self.arcs.append((a,b,cap,cost))

    def SetNodeSupply(self, node, supply):
        self.supplies.append((node,supply))

    def Solve(self):
        self.flow=np.zeros(len(self.arcs),dtype='int64')
        self.cost=np.zeros(1,dtype='int64')
        return self.native(len(self.arcs),np.asarray(self.arcs,dtype='int64'),
                           len(self.supplies),np.asarray(self.supplies,dtype='int64'),self.flow,self.cost)

    def OptimalCost(self): return int(self.cost[0])
    def NumArcs(self): return len(self.arcs)
    def Tail(self,i): return self.arcs[i][0]
    def Head(self,i): return self.arcs[i][1]
    def Flow(self,i): return self.flow[i]


def upstream_solver(source, native):
    tree=ast.parse((source/'nd/flow/min_cost_flow.py').read_text())
    definition=next(node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name=='min_cost_flow')
    module=ast.Module(body=[definition],type_ignores=[])
    scope=dict(np=np,itertools=itertools,logging=logging,random=random,
               pywrapgraph=SimpleNamespace(SimpleMinCostFlow=lambda:Graph(native)))
    exec(compile(module,'nd/flow/min_cost_flow.py','exec'),scope)
    return scope['min_cost_flow']
