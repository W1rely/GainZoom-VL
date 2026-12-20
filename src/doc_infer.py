import torch, json, random, io, hashlib, sys, time
from pathlib import Path
import pyarrow.parquet as pq
from PIL import Image
from transformers import AutoProcessor,Qwen3VLForConditionalGeneration
from pilot import match,size
p=AutoProcessor.from_pretrained("weights")
p.tokenizer.padding_side="left"
m=Qwen3VLForConditionalGeneration.from_pretrained("weights",dtype=torch.bfloat16).cuda().eval()
@torch.inference_mode()
def infer(images,questions,golds,low):
    prompts=[p.apply_chat_template([{"role":"user","content":[{"type":"image"},{"type":"text","text":q+"\nAnswer with only the short answer."}]}],tokenize=False,add_generation_prompt=True) for q in questions]
    x=p(text=prompts,images=images,return_tensors="pt",padding=True).to("cuda")
    t=time.perf_counter()
    out=m.generate(**x,do_sample=False,max_new_tokens=32,return_dict_in_generate=True,output_scores=low)
    ids=out.sequences[:,x.input_ids.shape[1]:]
    ans=p.batch_decode(ids,skip_special_tokens=True)
    tok=(x.input_ids==m.config.image_token_id).sum(1).tolist()
    sec=time.perf_counter()-t
    results=[]
    if low:
        probs=torch.stack([s.float().softmax(-1) for s in out.scores],1)
        top=probs.topk(2).values
        entropy=torch.special.entr(probs).sum(-1)
        eos=m.generation_config.eos_token_id
        mask=torch.isin(ids,torch.as_tensor(eos,device="cuda"))
        lens=torch.where(mask.any(1),mask.int().argmax(1)+1,ids.shape[1]).tolist()
    for j,a in enumerate(ans):
        row=dict(answer=a.strip(),ok=any(match(a,g) for g in golds[j]),tokens=tok[j],batch_seconds=sec)
        if low:
            n=lens[j]
            v=top[j,:n]
            e=entropy[j,:n]
            row.update(confidence=v[:,0].mean().item(),minimum=v[:,0].min().item(),entropy=e.mean().item(),peak=e.max().item(),margin=(v[:,0]-v[:,1]).min().item(),length=n)
        results.append(row)
    return results


def norm(a):
    return " ".join(a.lower().split())

def views(im):
    w,h=im.size
    if w>=h:
        boxes=[(0,0,round(.62*w),h),(round(.38*w),0,w,h)]
    else:
        boxes=[(0,0,w,round(.62*h)),(0,round(.38*h),w,h)]
    lo=im.resize(size(im,256),Image.Resampling.LANCZOS)
    high=im.resize(size(im,1024),Image.Resampling.LANCZOS)
    crops=[]
    for box in boxes:
        c=im.crop(box)
        crops.append(c.resize(size(c,512),Image.Resampling.LANCZOS))
    return [lo,high,*crops,lo.resize(high.size,Image.Resampling.LANCZOS)],boxes

bs=16
for shard in (0,1):
    path=Path(f"doc{shard}.parquet")
    while not path.exists():
        time.sleep(10)
    d=pq.read_table(path)
    print(shard,len(d),d.column_names,flush=True)
    dest=Path(f"v4_{shard}.jsonl")
    old=[json.loads(z) for z in dest.read_text().splitlines()] if dest.exists() else []
    assert all(r["index"]==j and r["shard"]==shard for j,r in enumerate(old))
    with dest.open("a") as f:
        for start in range(len(old),len(d),bs):
            rows=[]; imgs=[]
            for j,item in enumerate(d.slice(start,bs).to_pylist()):
                raw=item["image"]["bytes"]
                im=Image.open(io.BytesIO(raw)).convert("RGB")
                v,boxes=views(im)
                imgs.append(v)
                rows.append(dict(index=start+j,shard=shard,id=str(item["questionId"]),doc=str(item["docId"]),image=hashlib.sha256(raw).hexdigest(),original=im.size,boxes=boxes,question=item["question"],gold=item["answers"]))
            for k,key in enumerate(["low","high","cropA","cropB","up"]):
                ids=[i for i,r in enumerate(rows) if k<2 or norm(r["low"]["answer"])!=norm(r["high"]["answer"])]
                if not ids: break
                pred=infer([imgs[i][k] for i in ids],[rows[i]["question"] for i in ids],[rows[i]["gold"] for i in ids],True)
                for i,a in zip(ids,pred):
                    del a["ok"]
                    rows[i][key]=a
            for r in rows:
                print(json.dumps(r),file=f)
            f.flush()
            print(shard,start+len(rows),time.time(),flush=True)
