import pickle,csv
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from risk3 import *
rows=read("fresh.jsonl")
_,g,l,h=arrays(rows,"fresh_spec.jsonl")
fields=["confidence","minimum","entropy","peak","margin","length"]
a,b=[np.array([[r[k][s] for s in fields] for r in rows]) for k in ("low","high")]
x=np.c_[a,b,b-a]
pred=np.zeros(len(rows))
fold=np.zeros(len(rows),int)
models=[]
def fitgate(mask):
    t=mask&(l!=h)
    return make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=1000,random_state=42)).fit(x[t],l[t])
for k,(i,j) in enumerate(GroupKFold(5).split(x,groups=g)):
    assert not set(g[i])&set(g[j])
    gate=fitgate(~np.isin(g,g[j]))
    models.append(gate)
    fold[j]=k
    pred[j]=gate.predict_proba(x[j])[:,1]
with open("gate_oof.pkl","wb") as fp:
    pickle.dump(dict(fields=fields,threshold=.8,folds=models,refit=fitgate(np.ones(len(g),bool))),fp)
out={}
with open("gate_oof.csv","w",newline="") as fp:
    wr=csv.writer(fp)
    wr.writerow(["id","fold","risk_if_transition"])
    wr.writerows(zip([r["id"] for r in rows],fold,pred))
for pct in [10,25,50]:
    q=choose(-a[:,0],len(l)*pct//100)
    take=q&(pred<.8)
    y=np.where(take,h,l)
    ref=np.where(q,h,l)
    from experiment import ci
    out[pct]=dict(baseline=transitions(ref,l),explore=transitions(y,l),veto=int((q&~take).sum()),correct=int(y.sum()),ci2000=ci(y-ref,g))
print(out)
write("gate_oof.json",out)
