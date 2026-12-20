import csv,json,sys
from pathlib import Path
import numpy as np
from pilot import match
from evidence4 import norm,sim

def read(path):
    return [json.loads(s) for s in Path(path).read_text().splitlines()]
def metrics(name):
    rows=read(name+"_loc.jsonl")
    n=len(rows)
    assert len({r["index"] for r in rows})==n
    isdoc=name.startswith("doc")
    def correct(r,a):
        return int(any(norm(a)==norm(g) if isdoc else match(a,g) for g in r["gold"]))
    group,ix=np.unique([r["source"] for r in rows],return_inverse=True)
    counts=np.bincount(ix)
    draws=np.random.default_rng(20261219).integers(len(group),size=(5000,len(group)))
    denom=counts[draws].sum(1)
    def ci(v):
        return np.quantile(np.bincount(ix,weights=v)[draws].sum(1)/denom,[.025,.975]).tolist()
    ab={} if name=="doc2" else {r["index"]:r for r in read(name+"_ab.jsonl")}
    details=[]
    for r in rows:
        k=r["index"]
        a,b=r["low"],r["crop"]
        conflict=norm(a["answer"])!=norm(b["answer"])
        d=dict(index=k,source=r["source"],conflict=conflict,valid=r["point"] is not None)
        for method in ("low","center","crop","high","confidence","base","lora"):
            if method in ("base","lora") and name=="doc2":continue
            call=1
            if method in ("confidence","base","lora"):
                tok=sum(r[z]["tokens"] for z in ("low","locator","crop"))
                call=3
                key="low"
                if method=="confidence":
                    if b["confidence"]>a["confidence"]:key="crop"
                elif conflict:
                    u,v=ab[k][method]
                    if u-v<0:key="crop"
                    d[method+"_margin"]=(u-v)/2
                    tok+=ab[k]["tokens"]
                    call+=2
            else:
                key=method
                tok=r[key]["tokens"]
                if key=="crop":
                    tok+=r["locator"]["tokens"];call+=1
            z=r[key]["answer"]
            d[method]=correct(r,z)
            d[method+"_key"]=key
            d[method+"_tokens"]=tok
            d[method+"_calls"]=call
            if isdoc:d[method+"_anls"]=max(sim(norm(z),norm(g)) for g in r["gold"])
        details.append(d)
    if name!="doc2":assert set(ab)=={d["index"] for d in details if d["conflict"]}
    arr=lambda k:np.array([d[k] for d in details])
    l=arr("low")
    out=dict(n=n,groups=len(group),valid=int(arr("valid").sum()),conflicts=int(arr("conflict").sum()),methods={})
    for method in ("low","center","crop","high","confidence","base","lora"):
        if method not in details[0]:continue
        y=arr(method)
        result=dict(correct=int(y.sum()),accuracy=y.mean(),fix=int((y>l).sum()),harm=int((y<l).sum()),tokens=int(arr(method+"_tokens").sum()),calls=int(arr(method+"_calls").sum()))
        if isdoc:result["anls"]=arr(method+"_anls").mean()
        assert result["correct"]==l.sum()+result["fix"]-result["harm"]
        out["methods"][method]=result
    for a,b in [("crop","center"),("crop","high"),("lora","base"),("lora","high")]:
        if a in details[0]:
            delta=arr(a)-arr(b)
            out[a+"-"+b]=dict(net=int(delta.sum()),wins=int((delta>0).sum()),losses=int((delta<0).sum()),ci=ci(delta))
    with open(name+"_decisions.csv","w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=sorted(set().union(*details)))
        w.writeheader();w.writerows(details)
    print(name,n,out["valid"],{k:(v["correct"],v["fix"],v["harm"]) for k,v in out["methods"].items()})
    return out

if __name__=="__main__":
    names=sys.argv[1:]
    sources=set(json.loads(Path("source4.json").read_text()).values())
    hashes=set(json.loads(Path("prior_images.json").read_text())) if Path("prior_images.json").exists() else {r["image"] for f in ["v4_0.jsonl","v4_1.jsonl","batch.jsonl","fresh.jsonl"] for r in read(f)}
    for name in names:
        rows=read(name+"_loc.jsonl")
        assert not sources.intersection(r["source"] for r in rows)
        assert not hashes.intersection(r["image"] for r in rows)
        sources.update(r["source"] for r in rows)
        hashes.update(r["image"] for r in rows)
    results={name:metrics(name) for name in names}
    Path("results_5_7.json").write_text(json.dumps(results,indent=2))
    with open("table_5_7.csv","w",newline="") as f:
        w=csv.DictWriter(f,fieldnames="dataset n method correct accuracy fix harm tokens calls anls".split())
        w.writeheader()
        for name,out in results.items():
            for k,v in out["methods"].items():w.writerow(dict(dataset=name,n=out["n"],method=k,**v))
