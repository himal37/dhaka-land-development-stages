import os;os.environ['OMP_NUM_THREADS']=os.environ.get('NT','4')
import sys,json,time,numpy as np,warnings;warnings.filterwarnings('ignore')

import torch,torch.nn as nn,segmentation_models_pytorch as smp
from sklearn.linear_model import LogisticRegressionCV,LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import cohen_kappa_score,f1_score,confusion_matrix
torch.set_num_threads(int(os.environ.get('NT','4')))
T=json.load(open('tiles.json'));L=np.array(json.load(open('labels.json')));ids=json.load(open('rep.json'))
r2=list("DSFDPDPSFFFP"+"SSFPDSSPFFSP"+"DSPFFSFPPFPP"+"PDFPFPFDBSPF"+"DPFPDDDSPDBP"+"FPFPBBFFDPFF");assert len(r2)==72
a=L[ids];b=np.array(r2);res={}
res['repeat']=dict(n=72,agree=float((a==b).mean()),kappa=float(cohen_kappa_score(a,b)),diff=[(x,y) for x,y in zip(a.tolist(),r2) if x!=y])
site=np.array([t['site'] for t in T]);N={t['site']:t['N'] for t in T}
# shares: percentile bootstrap-free: Wilson with finite population correction on n
def wil(k,n,N):
  if N>n:n_=n*(N-1)/(N-n)
  p=k/n;z=1.96;d=1+z*z/n_;c=(p+z*z/2/n_)/d;h=z*np.sqrt(p*(1-p)/n_+z*z/4/n_**2)/d;return [p,max(0,c-h),min(1,c+h)]
res['shares']={s:dict(n=int((site==s).sum()),N=N[s],**{c:wil(int(((site==s)&(L==c)).sum()),int((site==s).sum()),N[s]) for c in 'FSPDBX'}) for s in N}
X=np.load('tiles.npy')
# features
g=X.astype(float).mean(3);hsv=X/255.
def cf(x):
  x=x/255.;q=np.percentile(x.reshape(-1,3),[10,25,50,75,90],axis=0).ravel();gr=x.mean(2);gy,gx=np.gradient(gr);m=np.hypot(gx,gy)
  ex=2*x[...,1]-x[...,0]-x[...,2];return np.r_[q,x.std((0,1)),ex.mean(),ex.std(),m.mean(),m.std(),np.percentile(m,[50,90,99])]
C=np.array([cf(x) for x in X])
sd=torch.load('../weights/r34z.pth',weights_only=True)
def enc():
  e=smp.encoders.get_encoder('resnet34',weights=None);e.load_state_dict(sd,strict=False) if 'fc.weight' not in sd else e.load_state_dict(dict(sd));return e
mu=torch.tensor([.485,.456,.406])[:,None,None];sg=torch.tensor([.229,.224,.225])[:,None,None]
XT=(torch.tensor(X).permute(0,3,1,2).float()/255-mu)/sg
XT=nn.functional.pad(XT,(0,21,0,21),mode='reflect')
e=enc().eval();w0=sd['conv1.weight'] if 'conv1.weight' in sd else None;assert w0 is not None and torch.equal(e.conv1.weight,w0)
F=[]
with torch.no_grad():
  for k in range(0,360,24):
    f=e(XT[k:k+24]);F.append(torch.cat([f[-1].mean((2,3)),f[-1].amax((2,3)),f[-2].mean((2,3))],1))
F=torch.cat(F).numpy()
np.savez('feat.npz',C=C,F=F)
