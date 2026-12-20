"""Independent replay of document decisions, costs, filters, and exported parameters."""
import json,csv,math
from pathlib import Path
def load(f):
    return json.loads(Path(f).read_text())
def text(a):
    return " ".join(a.lower().split())
def ans(r,k):
    return text(r[k]["answer"])
def ok(r,k):
    return ans(r,k) in set(map(text,r["gold"]))
def risk(cfg,x):
    z=cfg["intercept"]+sum(w*(a-u)/s for w,a,u,s in zip(cfg["coef"],x,cfg["mean"],cfg["scale"]))
    return 1/(1+math.exp(-z))
dev,test=[list(map(json.loads,Path(f"v4_{i}.jsonl").read_text().splitlines())) for i in range(2)]
assert len(dev)==len(test)==892
src=load("source4.json")
assert len(src)==1784
cfg=load("doc4_policy.json")
for prefix in ("doc4","doc4_source"):
    rows=[r for r in test if not any(d["image"]==r["image"] or d["doc"]==r["doc"] or d["id"]==r["id"] or (prefix=="doc4_source" and src[r["id"]]==src[d["id"]]) for d in dev)]
    scores=load(prefix+"_results.json")
    dec=list(csv.DictReader(open(prefix+"_decisions.csv")))
    assert len(rows)==scores["n"]==len(dec)
    rank=sorted(range(len(rows)),key=lambda i:rows[i]["low"]["confidence"])
    for pct in (25,50,100):
        chosen=set(rank[:len(rows)*pct//100])
        fix=harm=cost=calls=0
        for i,(r,d) in enumerate(zip(rows,dec)):
            assert r["id"]==d["id"]
            a,b=ans(r,"low"),ans(r,"high")
            assert ("cropA" in r)==(a!=b)
            x=[r[k][v] for k in ("low","high") for v in ("confidence","minimum","entropy","peak","margin","length")]
            assert abs(float(d["blind_risk"])-risk(cfg["blind"],x))<1e-8
            cost+=r["low"]["tokens"];calls+=1
            action="skip"
            if i in chosen:
                action="accept"
                cost+=r["high"]["tokens"];calls+=1
                if a!=b:
                    costs=[r[k]["tokens"] for k in ["cropA","cropB"]]
                    cost+=sum(costs);calls+=2
                    c={ans(r,"cropA"),ans(r,"cropB")}-{""}
                    if a in c and b not in c: action="veto"
            assert action==d[f"{pct}_evidence"]
            if action=="accept":
                fix+=int(not ok(r,"low") and ok(r,"high"))
                harm+=int(ok(r,"low") and not ok(r,"high"))
        q=scores[str(pct)]["evidence"]
        assert [fix,harm,cost,calls]==[q[k] for k in ["fixes","harms","tokens","calls"]]
    print(prefix,len(rows),"OK")
