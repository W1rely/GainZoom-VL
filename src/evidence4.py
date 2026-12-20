import json,csv,pickle,sys
from pathlib import Path
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

def read(i):
    return list(map(json.loads,Path(f"v4_{i}.jsonl").read_text(encoding="utf8").splitlines()))

def norm(a):
    return " ".join(a.lower().split())

def sim(a,b):
    if a==b: return 1.
    d=list(range(len(b)+1))
    for i,c in enumerate(a,1):
        new=[i]
        for j,v in enumerate(b,1):
            new.append(min(new[-1]+1,d[j]+1,d[j-1]+(c!=v)))
        d=new
    s=1-d[-1]/max(len(a),len(b))
    return s if s>.5 else 0.

def answer(r,k):
    return norm(r[k]["answer"])

def score(r,k):
    a=answer(r,k)
    g=[norm(z) for z in r["gold"]]
    return int(a in g),max(sim(a,z) for z in g)

def cues(r):
    lo,hi=[answer(r,k) for k in ("low","high")]
    fields=("confidence","minimum","entropy","peak","margin","length")
    x=[r[k][v] for k in ("low","high") for v in fields]
    c=[answer(r,k) for k in ("cropA","cropB")] if lo!=hi else []
    a,b=[int(bool(z) and z in c) for z in (lo,hi)]
    return x+[a,b]+[max([sim(z,w) for w in c if w and z]+[0.]) for z in (lo,hi)]

def train(rows):
    diff=[r for r in rows if score(r,"low")[0]!=score(r,"high")[0]]
    x=np.array([cues(r) for r in diff])
    y=[score(r,"low")[0] for r in diff]
    cfg=dict(n=len(rows),changes=len(y),harm=sum(y),threshold=.8,tolerance=.08,crop=.62,seed=42)
    print(cfg)
    for name,end in [("blind",12),("visual",16)]:
        model=make_pipeline(StandardScaler(),LogisticRegression(alpha=10,random_state=42,max_iter=2000)).fit(x[:,:end],y)
        with open("doc4_"+name+".pkl","wb") as f: pickle.dump(model,f)
        cfg[name]=dict(mean=model[0].mean_.tolist(),scale=model[0].scale_.tolist(),coef=model[1].coef_[0].tolist(),intercept=model[1].intercept_[0])
    Path("doc4_policy.json").write_text(json.dumps(cfg,indent=2))

def evaluate(dev,strict=False):
    prefix="doc4_source" if strict else "doc4"
    test=read(1)
    seen={k:{r[k] for r in dev} for k in ["doc","image","id"]}
    rows=[r for r in test if all(r[k] not in seen[k] for k in seen)]
    if strict:
        source=json.loads(Path("source4.json").read_text())
        used={source[r["id"]] for r in dev}
        rows=[dict(r,doc=source[r["id"]]) for r in rows if source[r["id"]] not in used]
    n=len(rows)
    assert n==len(set(r["id"] for r in rows)) and n>0
    x=np.array([cues(r) for r in rows])
    probs={}
    for name,end in [("blind",12),("visual",16)]:
        with open("doc4_"+name+".pkl","rb") as f:
            probs[name]=pickle.load(f).predict_proba(x[:,:end])[:,1]
    (l,la),(h,ha)=[np.array([score(r,k) for r in rows]).T for k in ("low","high")]
    diff=np.array([answer(r,"low")!=answer(r,"high") for r in rows])
    assert all(("cropA" in r)==z for r,z in zip(rows,diff))
    tokens={k:np.array([r.get(k,{}).get("tokens",0) for r in rows]) for k in ("low","high","cropA","cropB","up")}
    extra=tokens["cropA"]+tokens["cropB"]
    order=np.argsort(x[:,0],kind="stable")
    _,g=np.unique([r["doc"] for r in rows],return_inverse=True)
    counts=np.bincount(g)
    draws=np.random.default_rng(42).integers(len(counts),size=(5000,len(counts)))
    denom=counts[draws].sum(1)
    def ci(delta):
        w=np.bincount(g,weights=delta)
        return np.quantile(w[draws].sum(1)/denom,[.025,.975]).tolist()
    out=dict(raw=len(test),n=n,docs=len(counts),low=int(l.sum()),high=int(h.sum()),disagree=int(diff.sum()),low_anls=la.mean(),high_anls=ha.mean())
    details=[dict(id=r["id"],doc=r["doc"],low=int(l[j]),high=int(h[j]),local_low=x[j,12],local_high=x[j,13],blind_risk=probs["blind"][j],visual_risk=probs["visual"][j]) for j,r in enumerate(rows)]
    evidence=(x[:,12]==1)&(x[:,13]==0)
    up=np.array([bool(answer(r,"low")) and diff[i] and answer(r,"up")==answer(r,"low") for i,r in enumerate(rows)])
    for pct in [25,50,100]:
        sel=np.zeros(n,bool)
        sel[order[:n*pct//100]]=True
        base=np.where(sel,h,l)
        money=int((sel*(tokens["high"]+extra)).sum())
        matched=np.zeros(n,bool)
        matched[order]=np.cumsum(tokens["high"][order])<=money
        result={}
        for name,ask,veto,kind in [
            ("confidence",sel,np.zeros(n,bool),"none"),("equal_tokens",matched,np.zeros(n,bool),"none"),
            ("v3",sel,x[:,6]-x[:,0]<-.08,"none"),("evidence",sel,evidence,"crop"),
            ("up",sel,up,"up"),("require_high",sel,x[:,13]==0,"crop"),
            ("blind",sel,probs["blind"]>.8,"none"),("visual",sel,probs["visual"]>.8,"crop")]:
            veto=veto&ask&diff
            take=ask&~veto
            y=np.where(take,h,l)
            fixes=int((y>l).sum()); harms=int((y<l).sum())
            cost=tokens["low"]+ask*tokens["high"]
            calls=n+int(ask.sum())
            if kind!="none":
                cost+=ask*(extra if kind=="crop" else tokens["up"])
                calls+=int((ask&diff).sum())*(2 if kind=="crop" else 1)
            d=dict(queries=int(ask.sum()),veto=int(veto.sum()),fixes=fixes,harms=harms,correct=int(y.sum()),accuracy=y.mean(),anls=np.where(take,ha,la).mean(),tokens=int(cost.sum()),calls=calls,delta_ci=ci(y-base))
            assert d["correct"]==int(l.sum())+fixes-harms
            result[name]=d
            for j,r in enumerate(details):
                r[f"{pct}_{name}"]="veto" if veto[j] else "accept" if take[j] else "skip"
        assert result["equal_tokens"]["tokens"]<=result["evidence"]["tokens"]
        out[str(pct)]=result
    Path(prefix+"_results.json").write_text(json.dumps(out,indent=2))
    for name,items in [(prefix+"_decisions",details),(prefix+"_table",[dict(budget=k,method=m,**d) for k in ("25","50","100") for m,d in out[k].items()])]:
        with open(name+".csv","w",newline="") as f:
            w=csv.DictWriter(f,fieldnames=items[0].keys())
            w.writeheader(); w.writerows(items)
    print(n,out["25"]["evidence"])

if __name__=="__main__":
    {"train":train,"evaluate":evaluate,"strict":lambda d:evaluate(d,True)}[sys.argv[1]](read(0))
