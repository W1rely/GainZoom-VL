"""Run from GainZoom-VL with the V2 environment. Only load locally built pickle files."""
import json, pickle, hashlib, csv
import numpy as np
from pathlib import Path
from sklearn.model_selection import GroupKFold
from experiment import read,features,choose,train_scores

def write(name,data):
    Path(name).write_text(json.dumps(data,indent=2),encoding="utf8")

def arrays(rows,spec):
    d=dict(read(spec))
    x=np.array([features(r,d[r["id"]]) for r in rows])
    assert np.isfinite(x).all() and x.shape==(len(rows),30)
    return x,np.array([r["image"] for r in rows]),*[np.array([int(r[k]["ok"]) for r in rows]) for k in ("low","high")]

def parts(models,x):
    e,f,h=[models[k].predict_proba(x)[:,1] for k in ("error","fix","harm")]
    return np.stack([e*f,(1-e)*h])

def fit():
    old=read("batch.jsonl")
    assert len(old)==5000
    x,g,l,h=arrays(old,"spectral.jsonl")
    p=np.zeros((2,len(x)))
    for _,j in GroupKFold(5).split(x,groups=g):
        val=np.isin(g,g[j])
        _,models=train_scores(x,l,h,~val,val)
        p[:,j]=parts(models,x[j])
    cv=[]
    for w in [1,1.25,1.5,2,3,4]:
        m=choose(p[0]-w*p[1],len(x)//4)
        cv.append(dict(weight=w,fix=int(((h>l)&m).sum()),harm=int(((h<l)&m).sum())))
    w=min([r for r in cv if r["fix"]>=cv[0]["fix"]],key=lambda r:(r["harm"],-r["fix"],r["weight"]))["weight"]
    _,models=train_scores(x,l,h,np.ones(len(x),bool),np.arange(len(x))<1)
    cfg=dict(cv=cv,weight=w,primary_tolerance=.08,grid=[0,.04,.08,.12,.16])
    write("policy3.json",cfg)
    with open("router_v3.pkl","wb") as f:
        pickle.dump({k:models[k] for k in ["error","fix","harm"]},f)
    print(cfg)

def transitions(y,l):
    return int((y>l).sum()),int((y<l).sum())

def evaluate():
    rows=read("fresh.jsonl")
    assert len(rows)==len(set(r["id"] for r in rows))==2232
    old=read("batch.jsonl")
    assert not {r["id"] for r in old}&{r["id"] for r in rows}
    x,g,l,h=arrays(rows,"fresh_spec.jsonl")
    assert not set(g)&{r["image"] for r in old}
    cfg=json.loads(Path("policy3.json").read_text())
    with open("router_v2.pkl","rb") as f: v2=pickle.load(f)["models"]
    with open("router_v3.pkl","rb") as f: v3=pickle.load(f)
    f2,h2=parts(v2,x)
    f3,h3=parts(v3,x)
    conf=-x[:,0]
    risk=f3-cfg["weight"]*h3
    change=np.array([r["high"]["confidence"] for r in rows])+conf
    lo,hi=[np.array([r[k]["tokens"] for r in rows]) for k in ["low","high"]]
    _,gi=np.unique(g,return_inverse=True)
    count=np.bincount(gi)
    draws=np.random.default_rng(42).integers(len(count),size=(5000,len(count)),dtype=np.int32)
    denom=count[draws].sum(1)
    def interval(delta):
        z=np.bincount(gi,weights=delta)[draws].sum(1)/denom
        return np.quantile(z,[.025,.975]).tolist()
    output=dict(n=len(rows),images=len(count),low=int(l.sum()),high=int(h.sum()),all_changes=transitions(h,l),budgets={})
    decisions=[]
    for pct in [10,25,50]:
        k=len(rows)*pct//100
        main=choose(conf,k)
        ref=np.where(main,h,l)
        fix0,harm0=transitions(ref,l)
        out=dict()
        methods={"confidence":(conf,None),"v2":(f2-h2,None),"risk":(risk,None),"risk_gate":(risk,.08)}
        for t in cfg["grid"]:
            methods[f"gate_{t:.2f}"]=(conf,t)
        for name,(s,t) in methods.items():
            select=choose(s,k)
            take=select.copy()
            if t is not None:
                take[select]=change[select]>=-t
            y=np.where(take,h,l)
            a,b=transitions(y,l)
            assert y.sum()==l.sum()+a-b and select.sum()==k
            d=dict(queries=k,accepted=int(take.sum()),fix=a,harm=b,correct=int(y.sum()),accuracy=y.mean(),
                   mean_tokens=(lo+hi*select).mean(),retention=a/fix0 if fix0 else None,
                   strict=a>=fix0 and b<harm0,relaxed=a>=.95*fix0 and b<harm0)
            if pct==25:
                for key,delta in [("accuracy",y-ref),("fix",(y>l).astype(int)-(ref>l)),("harm",(y<l).astype(int)-(ref<l))]:
                    d[key+"_delta_ci"]=interval(delta)
                if not decisions:
                    decisions=[dict(id=r["id"],image=r["image"],low=int(l[j]),high=int(h[j]),pred_fix=f3[j],pred_harm=h3[j],delta_conf=change[j]) for j,r in enumerate(rows)]
                for j,r in enumerate(decisions):
                    r[name]="accept" if take[j] else "veto" if select[j] else "skip"
            out[name]=d
        output["budgets"][pct]=out
    write("results3.json",output)
    with open("decisions3.csv","w",newline="") as fp:
        writer=csv.DictWriter(fp,fieldnames=decisions[0].keys())
        writer.writeheader()
        writer.writerows(decisions)
    with open("table3.csv","w",newline="") as fp:
        writer=csv.DictWriter(fp,fieldnames=["budget","method",*output["budgets"][25]["confidence"]])
        writer.writeheader()
        for pct,methods in output["budgets"].items():
            for name,d in methods.items():
                writer.writerow(dict(budget=pct,method=name,**d))
    print(output["budgets"][25]["gate_0.08"])

if __name__=="__main__":
    import sys
    {"fit":fit,"evaluate":evaluate}[sys.argv[1]]()
