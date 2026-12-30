"""Bridge 0.5 vs CE on real pairs: paired differences per dataset, size and seed."""
import json,glob,sys,numpy as np
RUN=sys.argv[1] if len(sys.argv)>1 else 'ricci_training_real'
from scipy.stats import t
A={};T={}
for f in glob.glob(f"results/{RUN}/*/n*/*/seed*.json"):
    _,_,ds,n,tag,s=f.split("/"); r=json.load(open(f)); k=(ds,int(n[1:]),tag.split("_")[0],int(s[4:-5])); A[k]=r["head_acc"];T[k]=r["history"][-1]["train_acc"]
DS=["fmnist57","fmnist36","cifar01"];N=[16,32,64,256,1000];S=sorted({k[3] for k in A})
d=np.array([[[A[ds,n,"ceB",s]-A[ds,n,"ce",s] for s in S] for n in N] for ds in DS])
print(len(A),"runs; seeds",S,"min train acc",min(T.values()))
for i,ds in enumerate(DS):
    for j,n in enumerate(N):
        print(ds,n,"CE %.1f bridge %.1f diff %+.1f"%(*[np.mean([A[ds,n,a,s] for s in S]) for a in("ce","ceB")],d[i,j].mean()),"per seed",np.round(d[i,j],1))
for nm,x in (("n<=64",d[:,:3]),("n>=256",d[:,3:])):
    print(nm,"by dataset",np.round(x.mean((1,2)),2),"dataset x seed",np.round(x.mean(1),1).tolist())
    m=x.mean((0,1)); print("  pooled by seed",np.round(m,2),"mean %.2f +/- %.2f (95%%)"%(m.mean(),t.ppf(.975,len(m)-1)*m.std(ddof=1)/len(m)**.5),"cells won/lost",(x>0).sum(),(x<0).sum())
