import json,glob,numpy as np
A={}
for f in glob.glob("results/ricci_training_confirm/*/n*/*/seed*.json"):
    _,_,ds,n,t,s=f.split("/"); A[ds,int(n[1:]),t.split("_")[0],int(s[4:-5])]=json.load(open(f))["head_acc"]
DS=["circles","4circles","cylinders","tori","mnist17"];N=[16,32,64];S=sorted({k[3] for k in A})
d=np.array([[[A[ds,n,"ceB",s]-A[ds,n,"ce",s] for s in S] for n in N] for ds in DS])
print(len(A),"runs; seeds",S); np.set_printoptions(precision=1,suppress=True)
for i,ds in enumerate(DS): print(ds,"by size",d[i].mean(1),"mean %.2f"%d[i].mean(),"by seed",d[i].mean(0), "CE %.1f bridge %.1f"%(np.mean([A[ds,n,"ce",s] for n in N for s in S]),np.mean([A[ds,n,"ceB",s] for n in N for s in S])))
print("by size overall",d.mean((0,2))); m=d.mean((0,1)); print("pooled by seed",np.round(m,2),"mean %.2f"%m.mean())
from scipy.stats import t
print("95%% CI +/- %.2f"%(t.ppf(.975,len(m)-1)*m.std(ddof=1)/len(m)**.5),"cells won/lost",(d>0).sum(),(d<0).sum())
