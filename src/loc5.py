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
def infer(images,questions,golds,low,point=False):
    prompts=[p.apply_chat_template([{"role":"user","content":[{"type":"image"},{"type":"text","text":("Question: "+q+"\nLocate the visual evidence needed to answer. Output only its center point [x, y] in 0-1000 coordinates, origin top left." if point else q+"\nAnswer with only the short answer.")}]}],tokenize=False,add_generation_prompt=True) for q in questions]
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


import re
def getpoint(s):
    pairs=re.findall(r"(?<![.\d])(\d{1,4})\s*[,，]\s*(\d{1,4})(?![.\d])",s)
    return list(map(int,pairs[0])) if len(pairs)==1 and max(map(int,pairs[0]))<=1000 else None

def box(im,point):
    return tuple_box(im.size,point)

def tuple_box(wh,point):
    a=[];b=[]
    for n,z,k in zip(wh,point or [500,500],[.6,.44]):
        w=round(n*k)
        left=max(0,min(n-w,round(n*z/1000-w/2)))
        a.append(left);b.append(left+w)
    return a+b
def resize(im,n=512):
    return im.resize(size(im,n),Image.Resampling.LANCZOS)
def loadrows(f):
    return [json.loads(s) for s in Path(f).read_text().splitlines()]
def main():
    prev=set(json.loads(Path("source4.json").read_text()).values())
    seen=set(json.loads(Path("prior_images.json").read_text())) if Path("prior_images.json").exists() else {r["image"] for f in ("v4_0.jsonl","v4_1.jsonl","batch.jsonl","fresh.jsonl") for r in loadrows(f)}
    for name,n in [("doc2",512),("doc3",384),("chart5",256)]:
        path=Path(name+".parquet")
        while not path.exists(): time.sleep(10)
        data=pq.read_table(path)
        ids=random.Random(20261219).sample(range(len(data)),len(data))
        dest=Path(name+"_loc.jsonl")
        old=loadrows(dest) if dest.exists() else []
        pending=[]; images=[]; add=set(); hashes=set(); count=0
        def flush():
            if not pending:return
            q=[r["question"] for r in pending]
            g=[r["gold"] for r in pending]
            small=list(map(resize,images))
            points=infer(small,q,g,False,True)
            for r,im,z in zip(pending,images,points):
                r["point"]=getpoint(z["answer"])
                r["box"]=box(im,r["point"])
                r["locator"]=z
            for key,imgs in [("low",small),("crop",[resize(im.crop(r["box"])) for im,r in zip(images,pending)]),("center",[resize(im.crop(box(im,None))) for im in images]),("high",[resize(im,1024) for im in images])]:
                for r,z in zip(pending,infer(imgs,q,g,True)):
                    z.pop("ok")
                    r[key]=z
            with dest.open("a") as f:
                for r in pending: print(json.dumps(r),file=f)
            print(name,count,time.time(),flush=True)
            pending.clear();images.clear()
        for i in ids:
            item=data.slice(i,1).to_pylist()[0]
            raw=item["image"]["bytes"]
            h=hashlib.sha256(raw).hexdigest()
            src=str(item.get("ucsf_document_id",h))
            if src in prev or h in seen: continue
            hashes.add(h);add.add(src)
            count+=1
            if count<=len(old):
                assert old[count-1]["index"]==i
            else:
                im=Image.open(io.BytesIO(raw)).convert("RGB")
                images.append(im)
                pending.append(dict(dataset=name,index=i,image=h,source=src,original=im.size,question=item.get("question",item.get("query")),gold=item.get("answers",item.get("label"))))
                if len(images)==16:flush()
            if count==n:break
        flush()
        prev.update(add);seen.update(hashes)
        print("complete",name,count,flush=True)
if __name__=="__main__":main()
