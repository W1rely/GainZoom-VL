"""Independently replay every main-policy decision without accessing gold at selection."""
import csv,json,math
from pathlib import Path
from pilot import match
rows=list(map(json.loads,Path("fresh.jsonl").read_text().splitlines()))
prior={json.loads(s)["image"] for s in Path("batch.jsonl").read_text().splitlines()}
assert len(rows)==2232 and all(r["image"] not in prior for r in rows)
decisions=list(csv.DictReader(open("decisions3.csv")))
assert len(decisions)==len(rows)
cfg=json.load(open("policy3.json"))
ranking=sorted(range(len(rows)),key=lambda i:rows[i]["low"]["confidence"])
chosen=set(ranking[:len(rows)//4])
out=json.load(open("results3.json"))["budgets"]["25"]
for name,t in [("confidence",None),("gate_0.08",cfg["primary_tolerance"])]:
    fixes=harms=correct=nt=0
    for i,(r,d) in enumerate(zip(rows,decisions)):
        assert int(d["id"])==r["id"]
        a=r["low"]
        action="skip"
        nt+=a["tokens"]
        if i in chosen:
            b=r["high"]
            nt+=b["tokens"]
            action="accept" if t is None or b["confidence"]-a["confidence"]>=-t else "veto"
        assert d[name]==action
        pred=r["high"] if action=="accept" else a
        ok=lambda p:any(match(p["answer"],s) for s in r["gold"])
        correct+=int(ok(pred))
        fixes+=int(ok(pred) and not ok(a))
        harms+=int(not ok(pred) and ok(a))
    q=out[name]
    assert (correct,fixes,harms)==(q["correct"],q["fix"],q["harm"])
    assert math.isclose(q["mean_tokens"],nt/len(rows))
print("Verified disjoint hashes, query order, post-gate decisions, token cost and answer scores.")
