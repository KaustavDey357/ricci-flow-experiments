"""Ablation summary: CE vs bridge vs bridge without curvature (paired by seed and subset)."""
import json,glob,numpy as np
from scipy.stats import t
A={};T=[]
for f in glob.glob("results/ricci_training_ablation/*/n*/*/seed*.json"):
    _,_,ds,n,tag,s=f.split("/"); r=json.load(open(f)); A[ds,int(n[1:]),tag.split("_")[0],int(s[4:-5])]=r["head_acc"]; T.append(r["history"][-1]["train_acc"])
DS=["fmnist57","fmnist36","cifar01"];N=[16,32,64];S=sorted({k[3] for k in A})
X={a:np.array([[[A[d,n,a,s] for s in S] for n in N] for d in DS]) for a in("ce","ceB","ceBflat")}
print(len(A),"runs, seeds",S,"min train acc",min(T))
for i,d in enumerate(DS): print(d,{a:np.round(x[i].mean(1),1).tolist() for a,x in X.items()},"means",{a:round(x[i].mean(),2) for a,x in X.items()})
for nm,a,b in (("curvature bridge - CE","ceB","ce"),("no-curvature bridge - CE","ceBflat","ce"),("curvature - no curvature","ceB","ceBflat")):
    d=X[a]-X[b]; m=d.mean((0,1))
    print(nm,"per seed",np.round(m,2),"mean %+.2f +/- %.2f"%(m.mean(),t.ppf(.975,len(m)-1)*m.std(ddof=1)/len(m)**.5),"| dataset means",np.round(d.mean((1,2)),2),"dataset x seed",np.round(d.mean(1),1).tolist(),"won/lost",(d>0).sum(),(d<0).sum())
