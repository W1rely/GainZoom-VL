import hashlib, io, json, random, time, sys
from pathlib import Path
import torch
from torch import nn
from pilot import match, size

def fit(rows):
    torch.manual_seed(42)
    x=torch.stack([torch.load(r["feature"],map_location="cpu",weights_only=True) for r in rows])
    y=torch.tensor([int(r["high"]["ok"])-int(r["low"]["ok"]) for r in rows],dtype=torch.float)
    train=torch.tensor([int(r["image"],16)%5!=0 for r in rows])
    if train.all() or not train.any():
        return
    net=nn.Sequential(nn.LayerNorm(x.shape[1]),nn.Linear(x.shape[1],64),nn.GELU(),nn.Dropout(.15),nn.Linear(64,1))
    opt=torch.optim.AdamW(net.parameters(),lr=.0003)
    print("training",len(rows),"train",int(train.sum()),"val",int((~train).sum()),"labels",y.unique(return_counts=True))
    for epoch in range(10):
        net.train()
        for ids in train.nonzero().flatten()[torch.randperm(int(train.sum()))].split(32):
            loss=nn.functional.mse_loss(net(x[ids]).flatten(),y[ids])
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            pred=net(x[~train]).flatten()
            val=y[~train]
            k=max(1,len(val)//4)
            print(epoch+1,"val_mse",round((pred-val).square().mean().item(),5),
                  "top_quarter_net_fixes",int(val[pred.topk(k).indices].sum()))
    torch.save(net.state_dict(),f"router-{len(rows)}.pt")

def run(n):
    import pyarrow.parquet as pq
    from PIL import Image
    from transformers import AutoProcessor,Qwen3VLForConditionalGeneration
    data=pq.read_table("chart.parquet")
    print(data.column_names,len(data))
    idx=random.Random(42).sample(range(len(data)),len(data))
    assert n<=len(idx)
    Path("features").mkdir(exist_ok=True)
    log=Path("run.jsonl")
    rows=[json.loads(s) for s in log.read_text().splitlines()] if log.exists() else []
    assert [r["id"] for r in rows]==idx[:len(rows)]
    if len(rows)>=n:
        return fit(rows[:n])
    proc=AutoProcessor.from_pretrained("weights",local_files_only=True)
    model=Qwen3VLForConditionalGeneration.from_pretrained("weights",dtype=torch.bfloat16,local_files_only=True).cuda().eval()
    print("loaded",torch.cuda.get_device_name())
    @torch.inference_mode()
    def predict(img,q,gold,feat=None):
        msg=[{"role":"user","content":[{"type":"image"},{"type":"text","text":q+"\nAnswer with only the short answer."}]}]
        start=time.perf_counter()
        prompt=proc.apply_chat_template(msg,tokenize=False,add_generation_prompt=True)
        batch=proc(text=[prompt],images=[img],return_tensors="pt").to("cuda")
        states=[]
        def hook(module,args):
            if not states:
                states.append(args[0][0,-1].detach().float().clone())
        if feat:
            handle=model.lm_head.register_forward_pre_hook(hook)
        try:
            out=model.generate(**batch,do_sample=False,max_new_tokens=32,return_dict_in_generate=True,output_scores=bool(feat))
        finally:
            if feat:
                handle.remove()
        answer=proc.decode(out.sequences[0,batch.input_ids.shape[1]:],skip_special_tokens=True).strip()
        confidence=None
        if feat:
            confidence=torch.stack([s.float().softmax(-1).amax() for s in out.scores]).mean().item()
            torch.save(states[0].cpu(),feat)
        torch.cuda.synchronize()
        return dict(answer=answer,ok=any(match(answer,g) for g in gold),confidence=confidence,
                    seconds=time.perf_counter()-start,tokens=int((batch.input_ids==model.config.image_token_id).sum()))
    with log.open("a") as f:
        for i in idx[len(rows):n]:
            item=data.slice(i,1).to_pylist()[0]
            raw=item["image"]["bytes"]
            img=Image.open(io.BytesIO(raw)).convert("RGB")
            q,g=item["query"],item["label"]
            lo,hi=[img.resize(size(img,b),Image.Resampling.LANCZOS) for b in (256,1024)]
            feat=f"features/{i}.pt"
            r=dict(id=i,image=hashlib.sha256(raw).hexdigest(),feature=feat,question=q,gold=g,original=img.size,
                   low=predict(lo,q,g,feat),high=predict(hi,q,g),up=predict(lo.resize(hi.size,Image.Resampling.LANCZOS),q,g))
            assert 0<r["low"]["tokens"]<r["high"]["tokens"]==r["up"]["tokens"]
            print(json.dumps(r),file=f,flush=True)
            rows.append(r)
            if len(rows)%10==0 or len(rows)==1:
                from pilot import report
                print(report(rows))
            if len(rows) in {100,500,n}:
                fit(rows)

if __name__=="__main__":
    run(int(sys.argv[1]))
