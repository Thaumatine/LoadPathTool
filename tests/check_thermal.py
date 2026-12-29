"""Thermal expansion of a steel and an aluminium bar joined at both ends.

Free: closed loops inside. Both ends held: lines from support to support. One material,
free: no force at all. None of these has an applied load."""
import itertools
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "examples"))
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve
from example_indeterminate import S, C_, hex8i
from flowlines import SUPPORT
from forceflow import ForceFlow
from forceflow_view import flow_lines

AL={"steel":12e-6,"aluminium":23e-6}; H=5.
# two parallel bars (steel x<2, aluminium x>=4) joined by steel end blocks, along z
def model(fixed,dT,mats=("steel","aluminium"),P=0.):
    key,xyz,els={},{},{}
    def nd(p):
        k=tuple(int(v) for v in p)
        if k not in key: key[k]=len(key)+1; xyz[key[k]]=np.array(k,float)*H
        return key[k]
    for x,y,z in itertools.product(range(6),range(2),range(16)):
        cap=z<2 or z>=14
        if not cap and 2<=x<4: continue
        m=mats[0] if cap or x<2 else mats[1]
        els[len(els)+1]=("CHEXA",[nd(p) for p in (S+1)/2+[x,y,z]],1 if cap else (2 if x<2 else 3),m)
    N=3*len(xyz); I,J,V,KE=[],[],[],{}; F=np.zeros(N)
    for e,(t,nn,p,m) in els.items():
        X=np.array([xyz[n] for n in nn]); k=hex8i(X,C_(m)); d=np.concatenate([[3*n-3,3*n-2,3*n-1] for n in nn]); f=k@(AL[m]*dT*X.ravel()); KE[e]=(k,f,d); F[d]+=f
        I.append(np.repeat(d,24));J.append(np.tile(d,24));V.append(k.ravel())
    top=[n for k,n in key.items() if k[2]==16]; bot=[n for k,n in key.items() if k[2]==0]; A=np.zeros(N)
    for n in top: A[3*n-1]=-P/len(top)
    c=[n for k,n in key.items()]
    if fixed: fix=[3*n-3+i for n in bot+top for i in range(3)]
    else: a,b,g=key[(0,0,0)],key[(6,0,0)],key[(0,2,0)]; fix=[3*a-3,3*a-2,3*a-1,3*b-2,3*b-1,3*g-1]
    K=sp.csr_matrix((np.concatenate(V),(np.concatenate(I),np.concatenate(J))),(N,N)); free=np.setdiff1d(np.arange(N),fix); u=np.zeros(N); u[free]=spsolve(K[free][:,free].tocsc(),(F+A)[free])
    def ff(split=False):
        g=[]
        for e,(k,f,d) in KE.items():
            q=(f*(not split)-k@u[d]).reshape(8,3); g+=[(n,e,*q[i]) for i,n in enumerate(els[e][1])]
        R=(K@u-F-A).reshape(-1,3); r=[(n,*R[n-1]) for n in {i//3+1 for i in fix}]
        app=(A+(F if split else 0)).reshape(-1,3); return ForceFlow(xyz,{e:v[:3] for e,v in els.items()},g,[(n,*app[n-1]) for n in xyz if np.any(app[n-1])],r)
    return ff,els,u,KE

bars = lambda f, els: [f.section((0, 0, 40), (0, 0, 1), [e for e, v in els.items() if v[2] == p])["axial"] for p in (2, 3)]
worst = lambda f: max(v[1] for v in f.check().values())

g, els, _, _ = model(0, 100, ("steel", "steel")); assert max(np.linalg.norm(v) for v in g().gpf.values()) < 1e-6
g, els, _, _ = model(0, 100); f = g(); s, a = bars(f, els); print(f"free: steel {s:.0f} N, aluminium {a:.0f} N, check {worst(f):.0e}")
assert s > 100 and abs(s + a) < 1e-6 * s and worst(f) < 1e-9
L, w = flow_lines(f, (0, 0, 1), 50); assert np.isnan(w) and len(L) == 100
g, els, _, _ = model(1, 100); f = g(); s, a = bars(f, els); print(f"held: steel {s:.0f} N, aluminium {a:.0f} N, check {worst(f):.0e}")
L, w = flow_lines(f, (0, 0, 1), 50); print(f"held: {len(L)} lines of {w:.0f} N from support to support"); assert worst(f) < 1e-9
assert all(l["end"] == SUPPORT for l in L) and abs(len(L) * w + s + a) < .05 * abs(s + a)
print("ALL CHECKS PASSED")
