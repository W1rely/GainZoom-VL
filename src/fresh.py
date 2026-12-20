import torch, json, random, io, hashlib, sys, time
from pathlib import Path
import pyarrow.parquet as pq
from PIL import Image
from transformers import AutoProcessor,Qwen3VLForConditionalGeneration
from pilot import match,size
p=AutoProcessor.from_pretrained("weights")
p.tokenizer.padding_side="left"
m=Qwen3VLForConditionalGeneration.from_pretrained("weights",dtype=torch.bfloat16).cuda().eval()
data=pq.read_table("chart.parquet")
idx=random.Random(42).sample(range(len(data)),len(data))[5000:]
seen={json.loads(line)["image"] for line in open("batch.jsonl")}
idx=[i for i in idx if hashlib.sha256(data.slice(i,1).to_pylist()[0]["image"]["bytes"]).hexdigest() not in seen]
print("fresh",len(idx),flush=True)
dest=Path("fresh.jsonl")
old=[json.loads(l)["id"] for l in dest.read_text().splitlines()] if dest.exists() else []
assert old==idx[:len(old)]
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

bs=int(sys.argv[1])
with dest.open("a") as f:
    for start in range(len(old),len(idx),bs):
        rows=[]; lo=[]; hi=[]
        for i in idx[start:start+bs]:
            item=data.slice(i,1).to_pylist()[0]
            raw=item["image"]["bytes"]
            im=Image.open(io.BytesIO(raw)).convert("RGB")
            rows.append(dict(id=i,image=hashlib.sha256(raw).hexdigest(),original=im.size,question=item["query"],gold=item["label"],batch=start))
            lo.append(im.resize(size(im,256),Image.Resampling.LANCZOS))
            hi.append(im.resize(size(im,1024),Image.Resampling.LANCZOS))
        for key,imgs in [("low",lo),("high",hi)]:
            for r,res in zip(rows,infer(imgs,[r["question"] for r in rows],[r["gold"] for r in rows],True)):
                r[key]=res
        for r in rows:
            assert 0<r["low"]["tokens"]<r["high"]["tokens"]
            print(json.dumps(r),file=f)
        f.flush()
        print(start+len(rows),time.time(),flush=True)
