import pickle, sys, json
from example_bracket import *
from flowlines import FlowField, SUPPORT
from forceflow_view import flow_lines, smooth
O=pickle.load(open("bracket_results.pkl","rb")); NM={v:k for k,v in PID.items()}
def ff(D,els): f=ForceFlow(M["xyz"],{e:ELS[e] for e in els},()); [getattr(f,q).update(v) for q,v in D.items()]; return f
def state(cfg,x):
    a=O[cfg]["D"]; 
    if x==0: return ff(a,O[cfg]["els"])
    b=O["x-50" if cfg=="base" else cfg+"|x-50"]["D"]; z=np.zeros(3)
    if x>0: b={q:{k:2*a[q].get(k,z)-b[q].get(k,z) for k in set(a[q])|set(b[q])} for q in a}
    return ff(b,O[cfg]["els"])
def couple(f,n=60):
    """Lines from the joints being pulled to the joints being pressed (no net load along y)."""
    F=FlowField(f,(0,-1,0)); part=lambda t:f.elements[F.own[t]][2]
    g=-F.q[(F.kind==SUPPORT)&(F.q<0)].sum(); m=1500; t,l,w=F.seeds_support(g/m); out=[]
    for (p,h,e,z,v),s in zip(F.trace(t,l),t):
        if e==SUPPORT and part(z)!=part(s): out.append(dict(points=p,flux=h,end=e,start_part=part(s),end_part=part(z),own=F.own[v],uplift=False))
    out.sort(key=lambda o:(o["end_part"],o["start_part"])); k=max(1,round(len(out)/n)); return out[k//2::k],w*k,len(out)*w,F
if __name__=="__main__":
    from collections import Counter
    for x in (0,-50,50):
        f=state("base",x); t=time.time(); L,w,tot,F=couple(f); print("x",x,"couple lines",len(L),"per",round(w,1),"moved",round(tot),"seconds",round(time.time()-t),{f"{NM[a]}->{NM[b]}":c for (a,b),c in Counter((l["start_part"],l["end_part"]) for l in L).items()},"imb",f"{F.imbalance:.0e} {F.correction:.2f}")
        for r in("shelf","left rib","right rib"):
            s=set(EID[REG==r].tolist()); print("   via",r,sum(bool(s&set(l["own"].tolist())) for l in L))
        t=time.time(); L,w=flow_lines(f,(0,0,-1),80); print("   vertical",len(L),round(w,1),Counter((NM[l["end_part"]],l["uplift"]) for l in L),"ends",Counter(l["end"] for l in L),round(time.time()-t))
