"""Compare validation policies at equal numbers of second passes."""
import json, sys, torch
from torch import nn
from pathlib import Path
from pilot import report
n=int(sys.argv[1])
rows=[json.loads(s) for s in Path("run.jsonl").read_text().splitlines()[:n]]
assert len(rows)==n
val=[r for r in rows if int(r["image"],16)%5==0]
x=torch.stack([torch.load(r["feature"],map_location="cpu",weights_only=True) for r in val])
net=nn.Sequential(nn.LayerNorm(x.shape[1]),nn.Linear(x.shape[1],64),nn.GELU(),nn.Dropout(.15),nn.Linear(64,1))
net.load_state_dict(torch.load(f"router-{n}.pt",map_location="cpu",weights_only=True))
net.eval()
print("all",report(rows))
print("validation",report(val))
k=max(1,len(val)//4)
gain=torch.tensor([int(r["high"]["ok"])-int(r["low"]["ok"]) for r in val])
confidence=torch.tensor([r["low"]["confidence"] for r in val])
low=sum(r["low"]["ok"] for r in val)
print("second passes",k,"random expected accuracy",(low+k*gain.float().mean().item())/len(val))
for name,scores in [("uncertainty",-confidence),("router",net(x).detach().flatten()),("oracle",gain)]:
    selected=set(scores.topk(k).indices.tolist())
    correct=sum(r["high" if i in selected else "low"]["ok"] for i,r in enumerate(val))
    tokens=sum(r["low"]["tokens"]+(r["high"]["tokens"] if i in selected else 0) for i,r in enumerate(val))
    print(name,correct,len(val),correct/len(val),"mean tokens",tokens/len(val))
