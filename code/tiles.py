import rasterio,numpy as np,json
from rasterio.vrt import WarpedVRT
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.warp import transform_bounds,transform
from PIL import Image,ImageDraw,ImageFont
D='../data/';PX=.15;T=40;K=round(T/PX) # 267 px
S={'atimodel':'atimodel','atiother':'atiother','bhawal':'bhwaal housing','newvision':'newvision','safagreen':'safa green','rupali':'rupali city','silicon':'silicon city','bosila':'bosila_clip_300m'}
rng=np.random.default_rng(7);allt=[];A=[]
for n,f in S.items():
    with rasterio.open(D+f+'.tif') as s:
        l,b,r,t=transform_bounds(s.crs,'EPSG:32646',*s.bounds);W,H=int((r-l)/PX),int((t-b)/PX);TR=from_origin(l,t,PX,PX)
        with WarpedVRT(s,crs='EPSG:32646',transform=TR,width=W,height=H,resampling=Resampling.average,**({'add_alpha':True} if s.count==3 else {})) as v:a=v.read()
    nr,nc=H//K,W//K;al=(a[3,:nr*K,:nc*K]>0).reshape(nr,K,nc,K).mean((1,3));ok=al>=.95
    if n=='atiother':   # leave out the part already covered by the Ati Model image
        for i in range(nr):
            for j in range(nc):
                lo,la=transform('EPSG:32646','EPSG:4326',[l+(j+.5)*T],[t-(i+.5)*T])
                if la[0]>23.7180 and lo[0]<90.3376: ok[i,j]=False
    c=np.argwhere(ok);m=min(len(c),48 if n!='bosila' else 24);p=c[rng.permutation(len(c))[:m]]
    print(n,'full squares',len(c),'sampled',m,flush=True)
    for i,j in p:allt.append(dict(id=len(A),site=n,row=int(i),col=int(j),N=len(c)));A.append(np.moveaxis(a[:3,i*K:(i+1)*K,j*K:(j+1)*K],0,-1))
np.save('tiles.npy',np.stack(A));json.dump(allt,open('tiles.json','w'))
o=rng.permutation(len(A));json.dump(o.tolist(),open('order.json','w'))   # shuffled so the site is not known while labelling
ft=ImageFont.load_default(26)
for q in range(0,len(o),24):
    im=Image.new('RGB',(6*271,4*271),'white')
    for k,i in enumerate(o[q:q+24]):
        x,y=k%6*271,k//6*271;im.paste(Image.fromarray(A[i]),(x,y));d=ImageDraw.Draw(im);d.rectangle((x,y,x+46,y+28),fill='black');d.text((x+3,y),str(q+k),fill='yellow',font=ft)
    im.save(f'p{q//24:02d}.jpg',quality=88)
print(len(A))
