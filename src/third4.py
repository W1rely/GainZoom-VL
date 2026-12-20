from evidence4 import *
def run(rows,t,rate,save=False):
    sel=set(sorted(range(len(rows)),key=lambda i:rows[i]["low"]["confidence"])[:int(len(rows)*rate)])
    gains=loss=opp=changes=fix=harm=correct=0
    records=[]
    for i,r in enumerate(rows):
        a=score(r,"low")[0]
        b=score(r,"high")[0] if i in sel else a
        y=b
        if i in sel and "cropA" in r:
            choices=["cropA","cropB"]
            best=max(choices,key=lambda k:r[k]["confidence"])
            margin=r[best]["confidence"]-r["high"]["confidence"]
            unique=answer(r,best) not in {"",answer(r,"low"),answer(r,"high")}
            take=unique and margin>=t
            opportunity=not a and not b and any(score(r,k)[0] for k in choices)
            opp+=int(opportunity)
            if take:
                y=score(r,best)[0]
                changes+=1
            records.append([rate,r["id"],int(opportunity),best,margin,int(take),a,b,y])
        gains+=int(y>b);loss+=int(y<b)
        fix+=int(y>a);harm+=int(y<a);correct+=y
    if save:
        with open("doc4_third.csv","a",newline="") as f: csv.writer(f).writerows(records)
    return dict(t=t,changes=changes,opportunities=opp,gains=gains,losses=loss,fixes=fix,harms=harm,correct=correct)
dev=read(0)
cv=[run(dev,t,.25) for t in [0,.02,.05,.1,.2,2]]
t=max([a for a in cv if not a["losses"]],key=lambda a:(a["gains"],a["t"]))["t"]
ids={r["id"] for r in csv.DictReader(open("doc4_decisions.csv"))}
test=[r for r in read(1) if r["id"] in ids]
Path("doc4_third.csv").write_text("rate,id,opportunity,best,margin,take,low_ok,base_ok,final_ok\n")
result=dict(dev=cv,t=t,test={p:run(test,t,p,True) for p in [.25,.5,1]})
Path("doc4_third.json").write_text(json.dumps(result,indent=2))
print(result)

