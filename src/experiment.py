import json, re, pickle, platform
from pathlib import Path
import numpy as np
import sklearn
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
from pilot import report

def read(name):
    return list(map(json.loads,Path(name).read_text(encoding="utf8").splitlines()))

def features(row,spec):
    a=row["low"]
    q=row["question"].lower()
    w,h=row["original"]
    cues=[r"more|less|higher|lower|compar|than",r"sum|total|average|ratio|difference|product|percent",r"max|min|highest|lowest|largest|smallest|most|least",r"how many|number of",r"^is |^does |^are |^was |^do ",r"and|both|between",r"year|month|20\d\d"]
    v=[a[k] for k in ("confidence","minimum","entropy","peak","margin","length","tokens")]
    return v+[w/h,w*h,len(q),len(a["answer"]),len(re.findall(r"\d+",q))]+[int(bool(re.search(c,q))) for c in cues]+spec

def train_scores(X,l,h,t,v):
    m=dict(n_estimators=120,min_samples_leaf=15,max_features=.7,random_state=42,n_jobs=3)
    def prob(keep,target):
        model=ExtraTreesClassifier(**m).fit(X[keep],target[keep])
        return model,model.predict_proba(X[v])[:,1]
    err,pe=prob(t,1-l)
    fix,pf=prob(t & (l==0),h)
    harm,ph=prob(t & (l==1),1-h)
    scores=dict(confidence=-X[v,0],minimum=-X[v,1],entropy=X[v,3],error=pe,decomposed=pe*pf-(1-pe)*ph)
    models=dict(error=err,fix=fix,harm=harm)
    for name,end in [("uncertainty",7),("no_spectrum",19),("gain",X.shape[1])]:
        models[name]=ExtraTreesRegressor(**m).fit(X[t,:end],(h-l)[t])
        scores[name]=models[name].predict(X[v,:end])
    return scores,models

def choose(s,k):
    mask=np.zeros(len(s),bool)
    mask[np.argsort(-s,kind="stable")[:k]]=True
    return mask

def ci(delta,g):
    _,i=np.unique(g,return_inverse=True)
    d=np.bincount(i,weights=delta)
    n=np.bincount(i)
    ids=np.random.default_rng(42).integers(len(d),size=(2000,len(d)))
    return np.quantile(d[ids].sum(1)/n[ids].sum(1),[.025,.975]).tolist()

def main():
    rows=read("batch.jsonl")
    old=read("run.jsonl")
    assert len(rows)==len(set(r["id"] for r in rows))==5000 and len(old)==500
    assert all(r["id"]==s["id"] and r["image"]==s["image"] for r,s in zip(rows,old))
    spec=dict(read("spectral.jsonl"))
    X=np.array([features(r,spec[r["id"]]) for r in rows])
    assert X.shape==(5000,30) and np.isfinite(X).all()
    g=np.array([r["image"] for r in rows])
    dev=np.array([int(a,16)%5!=0 for a in g]) | np.isin(g,g[:500])
    test=~dev
    assert not set(g[test]) & set(g[dev])
    l,h,u=[np.array([int(r[k]["ok"]) for r in rows]) for k in ("low","high","up")]
    oof={}
    for _,j in GroupKFold(5).split(X[dev],groups=g[dev]):
        val=np.zeros(len(rows),bool)
        val[np.flatnonzero(dev)[j]]=True
        preds,_=train_scores(X,l,h,dev & ~val,val)
        for name,s in preds.items():
            oof.setdefault(name,np.zeros(len(rows)))[val]=s
    cv={key:int((h-l)[dev][choose(s[dev],int(dev.sum())//4)].sum()) for key,s in oof.items()}
    best=max(cv,key=cv.get)
    scores,models=train_scores(X,l,h,dev,test)
    with open("router_v2.pkl","wb") as f:
        pickle.dump(dict(selected=best,models=models,sklearn=sklearn.__version__),f)
    out=dict(python=platform.python_version(),numpy=np.__version__,sklearn=sklearn.__version__,cv=cv,selected=best,
             drift={k:sum(a[k]["answer"]!=b[k]["answer"] for a,b in zip(rows,old)) for k in ["low","high","up"]},
             all=report(rows),heldout=report([r for r,t in zip(rows,test) if t]),images=len(set(g[test])),budgets={})
    L,H,U=l[test],h[test],u[test]
    n=len(L)
    out["also_up"]=int(((L==0)&(H==1)&(U==1)).sum())
    out["auc"]={name:dict(error=roc_auc_score(1-L,s),fix_given_error=roc_auc_score(H[L==0],s[L==0])) for name,s in scores.items()}
    tok,hi=[np.array([r[k]["tokens"] for r in rows])[test] for k in ["low","high"]]
    for frac in [.1,.25,.5]:
        k=int(n*frac)
        baseline=choose(scores["confidence"],k)
        ref=np.where(baseline,H,L)
        result=dict(k=k,random=L.mean()+k/n*(H-L).mean(),oracle=L.mean()+min(k,int(((H-L)==1).sum()))/n)
        for name,s in scores.items():
            take=choose(s,k)
            y=np.where(take,H,L)
            result[name]=dict(correct=int(y.sum()),accuracy=y.mean(),fixes=int((y>L).sum()),harms=int((y<L).sum()),tokens=(tok+take*hi).mean(),delta=(y-ref).mean(),ci=ci(y-ref,g[test]))
        out["budgets"][str(frac)]=result
    with open("predictions.jsonl","w") as f:
        for j,i in enumerate(np.flatnonzero(test)):
            print(json.dumps(dict(id=rows[i]["id"],image=g[i],scores={k:s[j] for k,s in scores.items()})),file=f)
    Path("results.json").write_text(json.dumps(out,indent=2))
    print(cv,best,out["heldout"],out["budgets"]["0.25"][best])
if __name__=="__main__":
    main()
