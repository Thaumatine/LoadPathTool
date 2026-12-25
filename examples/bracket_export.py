import sys
from bracket_lines import *
import pyvista as pv
cfg=sys.argv[1]; r1=lambda a:[round(float(x),1) for x in a]
def pack(L):
    out=[]
    for l in L:
        P,h=smooth(l["points"],l["flux"],6.); i=np.unique(np.linspace(0,len(P)-1,min(110,max(4,int(len(P)*.55)))).astype(int)); out.append([(P[i]*10).round().astype(int).ravel().tolist(),NM[l["end_part"]]])
    return out
def surf(mask):
    g=pv.UnstructuredGrid(np.c_[np.full(mask.sum(),4),T[mask][:,:4]].ravel(),np.full(mask.sum(),10,np.uint8),X); s=g.extract_surface(algorithm="dataset_surface").clean().compute_normals(consistent_normals=True,auto_orient_normals=True,split_vertices=False)
    e=s.extract_feature_edges(35,boundary_edges=False,manifold_edges=False,non_manifold_edges=False); L=e.lines.reshape(-1,3)[:,1:]
    return dict(v=(s.points*10).round().astype(int).ravel().tolist(),f=s.regular_faces.ravel().tolist(),e=(e.points[L]*10).round().astype(int).ravel().tolist())
els=np.isin(EID,O[cfg]["els"]); isb=np.array([" B" in r for r in REG]); res=dict(id=cfg,surf=surf(els&~isb),x={},mass=round(float(VOL[els&~isb].sum()*2.7e-6),2))
if cfg=="base":
    res["bolts"]=surf(np.array([r.startswith("bolt") for r in REG])); res["block"]=surf(np.array([r.startswith("block") for r in REG]))
for x in (-50,0,50):
    f=state(cfg,x); a=O[cfg]; b=O["x-50" if cfg=="base" else cfg+"|x-50"]; k=-x/50
    lin=lambda q:np.asarray(a[q])+k*(np.asarray(b[q])-np.asarray(a[q]))
    L,w,tot,_=couple(f,60); n=90
    V,wv=flow_lines(f,(0,0,-1),n); good=[l for l in V if l["end"]==SUPPORT]
    if len(good)<60: V,wv=flow_lines(f,(0,0,-1),int(n*75/len(good))); good=[l for l in V if l["end"]==SUPPORT]
    res["x"][x]=dict(pull=pack(L),pullw=round(w,1),down=pack(good),downw=round(wv,1),joint=[r1(j) for j in lin("joint")],best=r1(lin("best")),bolt=r1(lin("bolt")),move=round(float(lin("move")[2])*1000,1),branch={g:r1(np.asarray(a["branch"][g])+k*(np.asarray(b["branch"][g])-np.asarray(a["branch"][g]))) for g in a["branch"]})
    print(cfg,x,len(L),len(good),"sum down",round(len(good)*wv),flush=True)
json.dump(res,open(f"{cfg.replace(' ','_')}.json","w"),separators=(",",":"))
