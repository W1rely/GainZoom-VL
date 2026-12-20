from loc5 import *
def corrected(r):
    if r["point"] is not None:return r["point"]
    v=re.fullmatch(r"\s*\[\s*(\d{1,4})\s*,\s*(\d{1,4})\s*,\s*(\d{1,4})\s*,\s*(\d{1,4})\s*\]\s*",r["locator"]["answer"])
    if v:
        a,b,c,d=map(int,v.groups())
        if a<=c<=1000 and b<=d<=1000:return [(a+c)/2,(b+d)/2]
    return None
for name in sys.argv[1:]:
    data=pq.read_table(name+".parquet")
    rows=loadrows(name+"_loc.jsonl")
    shift=None
    if name!="doc2":
        ids=sorted(range(len(rows)),key=lambda j:rows[j]["source"])
        shift=dict(zip(ids,ids[len(ids)//2:]+ids[:len(ids)//2]))
        assert all(r["source"]!=rows[shift[j]]["source"] for j,r in enumerate(rows))
    dest=Path(name+"_extra.jsonl")
    old=loadrows(dest) if dest.exists() else []
    for start in range(len(old),len(rows),16):
        batch=rows[start:start+16]
        out=[];todo=[]
        for j,r in enumerate(batch):
            point=corrected(r)
            rec=dict(index=r["index"],point=point,fixed=r["crop"])
            out.append(rec)
            if point!=r["point"]:todo.append((j,"fixed",point))
            if shift:
                other=rows[shift[start+j]]
                rec["donor"]=other["index"]
                todo.append((j,"shuffled",corrected(other)))
        for a in range(0,len(todo),16):
            group=todo[a:a+16]
            images=[];q=[];gold=[]
            for j,key,pt in group:
                r=batch[j]
                im=Image.open(io.BytesIO(data.slice(r["index"],1).to_pylist()[0]["image"]["bytes"])).convert("RGB")
                bbox=box(im,pt)
                out[j][key+"_box"]=bbox
                images.append(resize(im.crop(bbox)))
                q.append(r["question"]);gold.append(r["gold"])
            for (j,key,_),pred in zip(group,infer(images,q,gold,True)):
                pred.pop("ok")
                out[j][key]=pred
        with dest.open("a") as f:
            for rec in out:print(json.dumps(rec),file=f)
        print(name,start+len(batch),flush=True)
