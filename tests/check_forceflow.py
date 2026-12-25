"""Two elastic blocks, NON-matching meshes, unilateral contact + Coulomb friction."""
import numpy as np
from forceflow import ForceFlow
MU, KN, KT = 0.2, 1e6, 1e6
S = np.array([[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],[-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]])
def ke(X, E=2e5, nu=.3):
    l, m = E*nu/(1+nu)/(1-2*nu), E/2/(1+nu)
    C = np.diag([2*m]*3+[m]*3); C[:3,:3] += l; K = np.zeros((24,24))
    for g in S/np.sqrt(3):
        dN = np.array([[S[a,i]*np.prod([1+S[a,j]*g[j] for j in range(3) if j!=i])/8
                        for i in range(3)] for a in range(8)])
        J = dN.T@X; G = dN@np.linalg.inv(J).T; B = np.zeros((6,24))
        for a,(x,y,z) in enumerate(G):
            B[:,3*a:3*a+3] = [[x,0,0],[0,y,0],[0,0,z],[y,x,0],[0,z,y],[z,0,x]]
        K += B.T@C@B*np.linalg.det(J)
    return K
xyz, els = {}, {}
def block(o, L, n, pid):
    b = len(xyz)+1; i = lambda x,y,z: b+x+(n[0]+1)*(y+(n[1]+1)*z)
    for z in range(n[2]+1):
        for y in range(n[1]+1):
            for x in range(n[0]+1): xyz[i(x,y,z)] = np.array(o)+np.array(L)*[x,y,z]/n
    for z in range(n[2]):
        for y in range(n[1]):
            for x in range(n[0]):
                els[len(els)+1] = ("CHEXA",[i(x,y,z),i(x+1,y,z),i(x+1,y+1,z),i(x,y+1,z),
                    i(x,y,z+1),i(x+1,y,z+1),i(x+1,y+1,z+1),i(x,y+1,z+1)],pid)
    return i
nb, nt = (6,4,3), (5,3,3)
lo = block((0,0,0),(60,40,20),nb,1); up = block((13,7,20),(30,20,20),nt,2)
def solve(fx, fz):
    N = 3*len(xyz); K = np.zeros((N,N)); F = np.zeros(N); kes = {}
    dof = lambda nn: np.concatenate([[3*n-3,3*n-2,3*n-1] for n in nn])
    for e,(_,nn,_) in els.items():
        kes[e] = ke(np.array([xyz[n] for n in nn])); d = dof(nn); K[np.ix_(d,d)] += kes[e]
    top = [up(x,y,3) for x in range(6) for y in range(4)]
    for n in top: F[3*n-3] += fx/len(top); F[3*n-1] += fz/len(top)
    fix = [lo(x,y,0) for x in range(7) for y in range(5)]; fd = dof(fix)
    con = []
    for s in [up(x,y,0) for x in range(6) for y in range(4)]:
        p = xyz[s]/10; i,j = int(p[0]),int(p[1]); a,b = p[0]-i,p[1]-j
        con.append((s,[lo(i,j,3),lo(i+1,j,3),lo(i+1,j+1,3),lo(i,j+1,3)],
                    [(1-a)*(1-b),a*(1-b),a*b,(1-a)*b]))
    G = []
    for s,mm,w in con:
        g = np.zeros((3,N)); g[:,3*s-3:3*s] = np.eye(3)
        for m,c in zip(mm,w): g[:,3*m-3:3*m] = -c*np.eye(3)
        G.append(g)
    free = np.setdiff1d(np.arange(N), fd); u = np.zeros(N)
    # friction as secant stiffness k = min(KT, MU*pn/|slip|): converges to Coulomb's law
    st = [(True, KT)]*len(con)
    for it in range(600):
        KK = K.copy()
        for g,(on,k) in zip(G,st):
            if on: KK += KN*np.outer(g[2],g[2]) + k*g[:2].T@g[:2]
        v = np.zeros(N); v[free] = np.linalg.solve(KK[np.ix_(free,free)],F[free])
        new, t = [], []
        for g,(on,k) in zip(G,st):
            r = g@v; pn = max(-KN*r[2],0); s = np.linalg.norm(r[:2])
            t.append(np.r_[-k*r[:2], pn] if on else np.zeros(3))
            new.append((r[2]<0, min(KT, MU*pn/s) if s else KT))
        done = np.abs(v-u).max() < 1e-10*np.abs(v).max() and all(a[0]==b[0] for a,b in zip(st,new))
        u = v
        if done: break
        st = new
    assert done, "contact did not converge"
    gpf = []
    for e,(_,nn,_) in els.items():
        f = -(kes[e]@u[dof(nn)]).reshape(8,3); gpf += [(n,e,*f[a]) for a,n in enumerate(nn)]
    R = K@u-F
    for g,t_ in zip(G,t): R -= g.T@t_
    app = [(n,fx/len(top),0,fz/len(top)) for n in top]
    spc = [(n,*R[3*n-3:3*n]) for n in fix]; lk = []
    for (s,mm,w),t_ in zip(con,t):
        lk.append(("C1",s,*t_)); lk += [("C1",m,*(-c*t_)) for m,c in zip(mm,w)]
    slipn = sum(o and k < .999*KT for o,k in st); opn = sum(not o for o,_ in st)
    return gpf, app, spc, lk, {c[0] for c in con}, {m for c in con for m in c[1]}, slipn, opn
for fx in (0., 150.):
    gpf,app,spc,lk,S1,S2,ns,no = solve(fx,-1000.)
    ff = ForceFlow(xyz,els,gpf,app,spc,lk); c = ff.check()
    print(f"\nFx={fx:.0f} Fz=-1000 | slipping {ns}, open {no} of 24 | residuals",
          {k:f'{v[1]:.1e}' for k,v in c.items()})
    assert max(v[1] for v in c.values()) < 1e-6
    R = ff.link_resultants({"C1":S1})["C1"]; print("contact on upper block", R.round(4))
    assert np.allclose(R,[-fx,0,1000],atol=1e-2)
    inf = ForceFlow(xyz,els,gpf,app,spc); assert inf.check()["node"][1] > 1e-3
    inf.links_from_residual({n:"C1" for n in S1|S2})
    err = max(np.linalg.norm(inf.link[k]-ff.link[k]) for k in inf.link); print("inferred-contact error", f"{err:.1e}")
    assert err < 1e-2
    for d,tot in (((0,0,-1),1000.),((1,0,0),fx)):
        if not tot: continue
        E = ff.flow(d); inn=lambda k:sum(q for (u,v),q in E.items() if v==k)-sum(q for (u,v),q in E.items() if u==k)
        assert abs(inn("SUPPORT")-tot)<1e-3*tot and abs(inn("LOAD")+tot)<1e-3*tot
        bal = max(abs(inn(k)) for k in {x for e in E for x in e}-{"LOAD","SUPPORT"}); assert bal<1e-3*tot
        cross = sum(q*(1 if u[1] in S1 else -1) for (u,v),q in E.items() if u[0]==v[0]=="n" and (u[1] in S1)!=(v[1] in S1))
        assert abs(cross-tot)<1e-3*tot
        P = ff.paths(E,10**6); got=sum(w for w,_ in P)
        print("dir",d,"support",round(inn("SUPPORT"),2),"interface",round(cross,2),"| paths",len(P),"carry",round(got,2),"| top 20:",round(sum(w for w,_ in P[:20]),1))
        assert abs(got-tot)<2e-2*tot
    # element vectors must equal -V*sigma.d : mean vertical flux check in upper block
    J = ff.element_vectors((0,0,-1)); assert abs(sum(J[e][2] for e in els if els[e][2]==2)/20+1000)<60
Fe,Fn = ff.flux((0,0,-1)); V = ff.volumes()
assert np.isclose(sum(V.values()), 60*40*20+30*20*20)
# flux must equal -sigma.d, with sigma recovered independently from element virials
for e in els:
    c = np.mean([xyz[n] for n in els[e][1]],0)
    sig = -sum(np.outer(xyz[n]-c, f) for (n,k),f in ff.gpf.items() if k==e)/V[e]
    assert np.allclose(sig, sig.T, atol=1e-6) and np.allclose(Fe[e], -sig@[0,0,-1])
ff.write_vtk("demo",(0,0,-1)); print("\nALL CHECKS PASSED")
