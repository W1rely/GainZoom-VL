from pilot import match, report, size
from PIL import Image
assert match("105","100") and not match("106","100")
assert match(" YES","Yes") and match("25%","0.25") and not match("1","0")
assert size(Image.new("RGB",(512,512)),256)==(512,512)
rows=[dict(low=dict(ok=l),high=dict(ok=h),up=dict(ok=u)) for l,h,u in [(0,1,0),(1,0,0),(0,1,1),(0,0,0)]]
assert report(rows)==dict(n=4,low=.25,high=.5,up=.25,fixes=2,regressions=1,high_only=1,oracle=.75)
print("OK")
