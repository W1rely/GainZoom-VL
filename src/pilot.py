import argparse
import json
import math
import time
from pathlib import Path

def match(pred, gold):
    def number(s):
        return float(s[:-1])/100 if s.endswith("%") else float(s)
    a, b = pred.strip().lower(), gold.strip().lower()
    if a == b:
        return True
    try:
        return math.isclose(number(a), number(b), abs_tol=abs(number(b))*.05, rel_tol=0)
    except ValueError:
        return False

def size(image, budget):
    ratio = image.width / image.height
    return tuple(32*max(1,round(math.sqrt(budget*r))) for r in (ratio,1/ratio))

def report(rows):
    n = len(rows)
    low, high, up = [[r[k]["ok"] for r in rows] for k in ("low","high","up")]
    fixes = sum(h and not l for l,h in zip(low,high))
    return dict(n=n, low=sum(low)/n, high=sum(high)/n, up=sum(up)/n,
                fixes=fixes, regressions=sum(l and not h for l,h in zip(low,high)),
                high_only=sum(h and not l and not u for l,h,u in zip(low,high,up)),
                oracle=(sum(low)+fixes)/n)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--n",type=int,default=20)
    p.add_argument("--model",default="Qwen/Qwen3-VL-4B-Instruct")
    p.add_argument("--out",default="pilot.jsonl")
    args=p.parse_args()
    import torch
    from datasets import load_dataset
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    from PIL import Image
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    ds=load_dataset("HuggingFaceM4/ChartQA",split="train").shuffle(seed=42)
    assert 0 < args.n <= len(ds)
    path=Path(args.out)
    rows=[json.loads(s) for s in path.read_text(encoding="utf8").splitlines()] if path.exists() else []
    for i,r in enumerate(rows):
        assert (r["i"],r["model"],r["data"]) == (i,args.model,ds._fingerprint)
    if len(rows)>=args.n:
        print(report(rows[:args.n]))
        return
    proc=AutoProcessor.from_pretrained(args.model)
    model=Qwen3VLForConditionalGeneration.from_pretrained(args.model,dtype=torch.bfloat16).to("cuda").eval()

    @torch.inference_mode()
    def predict(img, item):
        messages=[{"role":"user","content":[{"type":"image","image":img},
                  {"type":"text","text":item["query"]+"\nAnswer with only the short answer."}]}]
        torch.cuda.synchronize()
        start=time.perf_counter()
        inputs=proc.apply_chat_template(messages,tokenize=True,add_generation_prompt=True,
                                        return_dict=True,return_tensors="pt").to("cuda")
        out=model.generate(**inputs,max_new_tokens=32,do_sample=False)
        ids=out[0,inputs.input_ids.shape[1]:]
        answer=proc.decode(ids,skip_special_tokens=True).strip()
        torch.cuda.synchronize()
        return dict(answer=answer,seconds=time.perf_counter()-start,
                    tokens=int((inputs.input_ids==model.config.image_token_id).sum()),
                    ok=any(match(answer,g) for g in item["label"]))

    with path.open("a",encoding="utf8") as f:
        for i in range(len(rows),args.n):
            item=ds[i]
            img=item["image"].convert("RGB")
            resize=Image.Resampling.LANCZOS
            lo=img.resize(size(img,256),resize)
            hi=img.resize(size(img,1024),resize)
            row=dict(i=i,model=args.model,data=ds._fingerprint,original=img.size,
                     question=item["query"],gold=item["label"],low=predict(lo,item),
                     high=predict(hi,item),up=predict(lo.resize(hi.size,resize),item))
            assert 0 < row["low"]["tokens"] < row["high"]["tokens"] == row["up"]["tokens"]
            print(json.dumps(row),file=f,flush=True)
            rows.append(row)
            if len(rows)%10==0:
                print(report(rows),flush=True)
    print(report(rows))

if __name__=="__main__":
    main()
