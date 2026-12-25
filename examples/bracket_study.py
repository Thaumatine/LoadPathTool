"""Rib and mass-position variants of example_bracket.py, one per run (each takes ~30 s).

    python bracket_study.py base            # or "no left rib", "no ribs", "+25% shelf" ...
    python bracket_study.py "base|x-50"     # same, mass moved 50 mm sideways
    BRACKET=centre python bracket_study.py centre
Results are collected in bracket_results.pkl, which bracket_lines.py and
bracket_export.py read."""
import pickle, sys, time
from example_bracket import *
from loadpath_tools import branch_balance
P=np.array([[x,0.,z] for x,z in BOLTS.values()]); names=list(BOLTS); OUT=pickle.load(open('bracket_results.pkl','rb')) if os.path.exists('bracket_results.pkl') else {}
def pick(regs,els):
    return [int(e) for e,r,t in zip(EID,REG,T) if r in regs and int(e) in els]
def run(key,offset=(0,0),keep=True,m=None,**kw):
    t=time.time(); m=m or Bracket(**kw)
    if m.pre is None: m.tighten()
    u0,q0,_,_=m.pre; u,q,_,i=m.service(offset); J=joint_forces(q,q0); F=np.array(list(J.values()))
    ax=F[:,1]; A=np.c_[np.ones(5),P[:,0],P[:,2]]; best=A@np.linalg.lstsq(A,ax,rcond=None)[0]
    r=dict(joint=F,best=best,bolt=np.array([(q-q0)[CG=="head "+b,1].sum() for b in names]),move=(u-u0).reshape(-1,3)[TOP].mean(0),work=float(m.F@(u-u0)),sliding=i["sliding"],offset=offset)
    A0=m.force(u0,q0,m.a,0*m.F); B=m.force(u,q,m.a,m.F); D=B.minus(A0); r["check"]=max(v[1] for v in D.check().values())
    br={}
    for g in ("shelf","left rib","right rib","centre rib"):
        es=pick([g],D.elements)
        if es: br[g]=D.section((0,50,0),(0,-1,0),es)["force"]*-1
    r["branch"]=br
    if keep: r["D"]={k:dict(getattr(D,k)) for k in("gpf","app","spc","link")}; r["els"]=sorted(D.elements)
    r["du"]=u-u0; OUT[key]=r
    print(f"{key:14s} axial {ax.round()} best {best.round()} | down {F[:,2].round()} | side {F[:,0].round()} | move z {r['move'][2]*1000:.1f} um | branch",{k:v.round().tolist() for k,v in br.items()},f"chk {r['check']:.0e} {time.time()-t:.0f}s",flush=True); pickle.dump(OUT,open("bracket_results.pkl","wb")); return m

CASES={"base":{},"no left rib":dict(skip=("left rib",)),"no right rib":dict(skip=("right rib",)),"no ribs":dict(skip=("left rib","right rib")),**{"+25% "+r:dict(keep=False,scale={r:1.25}) for r in ("flange","bosses","shelf","pad","left rib","right rib")}}
k=sys.argv[1] if len(sys.argv)>1 else 'base'
if k=="centre": run("centre rib",keep=True); print({r:round(VOL[REG==r].sum()/1000) for r in set(REG) if " B" not in r})
elif k.endswith("|x-50"): run("x-50" if k=="base|x-50" else k,(-50,0),**CASES.get(k[:-5],{}))
else: run(k,**CASES[k])
