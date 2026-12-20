"""Audit preferences and costs, replay counterfactual crop comparisons by group."""
from score57 import *
import torch
weights=[torch.load(f,weights_only=True,map_location="cpu") for f in ("adapter6_first.pt","adapter6.pt")]
assert weights[0].keys()==weights[1].keys()
assert sum(t.numel() for t in weights[1].values())==327680
assert all(torch.isfinite(t).all() for w in weights for t in w.values())
assert any(not torch.equal(weights[0][k],v) for k,v in weights[1].items())
results=json.load(open("results_5_7.json"))
summary={}
with open("extra5.csv","w",newline="") as fp:
    writer=csv.writer(fp)
    writer.writerow(["dataset","index","source","recovered_box","fixed_correct","donor","shuffled_correct","point","fixed_box"])
    for name in ["doc2","doc3","chart5"]:
        rows=read(name+"_loc.jsonl"); n=len(rows)
        extra=read(name+"_extra.jsonl")
        assert len(extra)==n and all(r["index"]==e["index"] for r,e in zip(rows,extra))
        lookup={r["index"]:r for r in rows}
        group,gi=np.unique([r["source"] for r in rows],return_inverse=True)
        draws=np.random.default_rng(20261219).integers(len(group),size=(5000,len(group)))
        den=np.bincount(gi)[draws].sum(1)
        def correct(r,z):
            return int(any(norm(z["answer"])==norm(s) if name!="chart5" else match(z["answer"],s) for s in r["gold"]))
        def stats(delta):
            d=np.bincount(gi,weights=delta)[draws].sum(1)/den
            return dict(net=int(delta.sum()),ci=np.quantile(d,[.025,.975]).tolist())
        q=results[name]["methods"]
        out=dict(n=n,recovered=0)
        fix=[];other=[];orig=[]
        if name=="doc2":
            pairs=dict(json.load(open("pairs6.json")))
            expected={}
        else:
            ab={z["index"]:z for z in read(name+"_ab.jsonl")}
            assert {e["donor"] for e in extra}==set(lookup)
            totals=dict(base=0,lora=0)
        for r,e in zip(rows,extra):
            idx=r["index"]
            a=correct(r,r["low"]);b=correct(r,r["crop"])
            orig.append(b)
            fix.append(correct(r,e["fixed"]))
            flag=r["point"]!=e["point"]
            out["recovered"]+=int(flag)
            if not flag:assert r["crop"]==e["fixed"]
            if name=="doc2":
                if a!=b:expected[idx]="low" if a else "crop"
            else:
                donor=lookup[e["donor"]]
                assert r["source"]!=donor["source"]
                other.append(correct(r,e["shuffled"]))
                for method in totals:
                    value=a
                    if idx in ab:
                        u,v=ab[idx][method]
                        assert np.isfinite([u,v]).all()
                        if v>u:value=b
                    totals[method]+=value
            writer.writerow([name,idx,r["source"],flag,fix[-1],e.get("donor"),other[-1] if other else "",e["point"],e.get("fixed_box",r["box"])])
        if name=="doc2":assert expected==pairs
        else:
            assert all(q[k]["correct"]==v for k,v in totals.items())
            assert q["base"]["tokens"]==q["lora"]["tokens"]
            out["shuffled"]=sum(other)
            out["fixed_minus_shuffled"]=stats(np.subtract(fix,other))
        out["fixed"]=sum(fix)
        out["fixed_minus_original"]=stats(np.subtract(fix,orig))
        out["tokens"]=sum(r["locator"]["tokens"]+e["fixed"]["tokens"] for r,e in zip(rows,extra))
        summary[name]=out
print(summary)
Path("extra5.json").write_text(json.dumps(summary,indent=2))
