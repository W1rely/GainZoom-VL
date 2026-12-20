import json
from pathlib import Path
def load(name):
    return json.loads(Path(name).read_text(encoding="utf-8-sig"))
p=load("results.json")["budgets"]["0.25"]
assert (p["no_spectrum"]["correct"],p["confidence"]["correct"])==(606,607)
q=load("results3.json")["budgets"]["25"]
assert (q["gate_0.08"]["fix"],q["gate_0.08"]["harm"])==(79,31)
v=load("doc4_results.json")["25"]
assert (v["evidence"]["correct"],v["equal_tokens"]["correct"])==(666,707)
for name,r in load("results_5_7.json").items():
    m=r["methods"]
    for rec in m.values():
        assert rec["correct"]==m["low"]["correct"]+rec["fix"]-rec["harm"]
        assert abs(rec["accuracy"]-rec["correct"]/r["n"])<1e-10
    assert load("extra5.json")[name]["fixed"]==m["crop"]["correct"]+load("extra5.json")[name]["fixed_minus_original"]["net"]
    print(name,r["n"],"high-resolution accuracy",round(m["high"]["accuracy"],4))
assert "'fixes': 41, 'regressions': 15" in Path("eval500.txt").read_text()
print("Summary checks passed")
