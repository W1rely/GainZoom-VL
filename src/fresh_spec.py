import pyarrow.parquet as pq
import io, json, random
from PIL import Image
import numpy as np
from pilot import size
d=pq.read_table("chart.parquet")
idx=random.Random(42).sample(range(len(d)),len(d))[5000:]
with open("fresh_spec.jsonl","w") as f:
    for i in idx:
        img=Image.open(io.BytesIO(d.slice(i,1).to_pylist()[0]["image"]["bytes"]))
        g=np.asarray(img.resize(size(img,256),Image.Resampling.LANCZOS).convert("L"),dtype=float)/255
        h,w=g.shape
        p=np.abs(np.fft.fft2((g-g.mean())*np.outer(np.hanning(h),np.hanning(w))))**2
        p/=p.sum()+1.e-12
        y=np.abs(np.fft.fftfreq(h))[:,None]
        x=np.abs(np.fft.fftfreq(w))[None,:]
        r=np.hypot(x,y)
        features=[p[r>v].sum() for v in [.1,.2,.3,.4]]+[(r*p).sum(),(x*p).sum(),(y*p).sum(),-(p*np.log(p+1.e-15)).sum(),g.std(),np.abs(np.diff(g,axis=0)).mean(),np.abs(np.diff(g,axis=1)).mean()]
        print(json.dumps([i,features]),file=f)
