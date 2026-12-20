"""Frozen Qwen3-VL with Q,V LoRA; reference-relative binary preference objective."""
from loc5 import *
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(20261219)
m.requires_grad_(False)
class Adapter(nn.Module):
    active=True
    def __init__(self,layer):
        super().__init__()
        self.base=layer
        self.a=nn.Linear(layer.in_features,8,bias=False,device="cuda")
        self.b=nn.Linear(8,layer.out_features,bias=False,device="cuda")
        nn.init.zeros_(self.b.weight)
    def forward(self,x):
        out=self.base(x)
        if Adapter.active:
            out=out+(2*self.b(self.a(x.float()))).to(out.dtype)
        return out

for layer in m.model.language_model.layers[-4:]:
    for k in ("q_proj","v_proj"):
        setattr(layer.self_attn,k,Adapter(getattr(layer.self_attn,k)))
params={k:v for k,v in m.named_parameters() if v.requires_grad}
assert len(params)==16
ab=[p.tokenizer.encode(z,add_special_tokens=False) for z in ("A","B")]
assert all(len(z)==1 for z in ab)
print("trainable",sum(v.numel() for v in params.values()),ab,flush=True)

def right(r,k):
    return r[k]["answer"].lower().split() in [z.lower().split() for z in r["gold"]]

def makebatch(data,rows):
    prompts=[];imgs=[]
    for r in rows:
        raw=data.slice(r["index"],1).to_pylist()[0]["image"]["bytes"]
        assert hashlib.sha256(raw).hexdigest()==r["image"]
        im=Image.open(io.BytesIO(raw)).convert("RGB")
        views=[resize(im),resize(im.crop(r["box"]))]
        for a,b in [("low","crop"),("crop","low")]:
            t="Full page and detail. Choose the better answer to this question: "+r["question"]+"\nA: "+r[a]["answer"]+"\nB: "+r[b]["answer"]+"\nReply with A or B only."
            msg=[{"role":"user","content":[{"type":"image"},{"type":"image"},{"type":"text","text":t}]}]
            prompts.append(p.apply_chat_template(msg,tokenize=False,add_generation_prompt=True))
            imgs.extend(views)
    return p(text=prompts,images=imgs,return_tensors="pt",padding=True).to("cuda")

def odds(x,active):
    Adapter.active=active
    z=m(**x,use_cache=False,logits_to_keep=1).logits[:,-1].float()
    return (z[:,ab[0][0]]-z[:,ab[1][0]]).reshape(-1,2)

def trained():
    return {k:v.detach().cpu().clone() for k,v in params.items()}

def train():
    data=pq.read_table("doc2.parquet")
    rows=[r for r in loadrows("doc2_loc.jsonl") if right(r,"low")!=right(r,"crop")]
    random.Random(20261219).shuffle(rows)
    assert rows
    opt=torch.optim.AdamW(params.values(),lr=1e-4,weight_decay=.01)
    print("pairs",len(rows),flush=True)
    Path("pairs6.json").write_text(json.dumps([[r["index"],"low" if right(r,"low") else "crop"] for r in rows]))
    for i in range(0,len(rows),4):
        batch=rows[i:i+4]
        x=makebatch(data,batch)
        with torch.no_grad(): ref=odds(x,False)
        z=odds(x,True)
        signs=torch.tensor([[1,-1] if right(r,"low") else [-1,1] for r in batch],device="cuda")
        loss=-F.logsigmoid(.2*signs*(z-ref)).mean()
        opt.zero_grad()
        loss.backward()
        grad=nn.utils.clip_grad_norm_(params.values(),1.,error_if_nonfinite=True)
        opt.step()
        print(i,len(batch),loss.item(),grad.item(),flush=True)
        if i==0:torch.save(trained(),"adapter6_first.pt")
    assert any(v.abs().max()>0 for k,v in params.items() if ".b." in k)
    torch.save(trained(),"adapter6.pt")

@torch.no_grad()
def test(name):
    data=pq.read_table(name+".parquet")
    rows=[r for r in loadrows(name+"_loc.jsonl") if r["low"]["answer"].lower().split()!=r["crop"]["answer"].lower().split()]
    dest=Path(name+"_ab.jsonl")
    old=loadrows(dest) if dest.exists() else []
    assert all(r["index"]==rows[j]["index"] for j,r in enumerate(old))
    with dest.open("a") as f:
        for i in range(len(old),len(rows),6):
            batch=rows[i:i+6]
            x=makebatch(data,batch)
            ref=odds(x,False).tolist()
            z=odds(x,True).tolist()
            tokens=(x.input_ids==m.config.image_token_id).sum(1).reshape(-1,2).sum(1).tolist()
            for r,u,v,t in zip(batch,ref,z,tokens):
                print(json.dumps(dict(index=r["index"],base=u,lora=v,tokens=t)),file=f)
            f.flush()
            print(name,i+len(batch),len(rows),flush=True)

if __name__=="__main__":
    if sys.argv[1]=="fit":
        train()
    else:
        state=torch.load("adapter6.pt",map_location="cpu",weights_only=True)
        assert state.keys()==params.keys()
        with torch.no_grad():
            for key,param in params.items():param.copy_(state[key])
        for name in sys.argv[1:]: test(name)
