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
sd=torch.load('../weights/r34z.pth',weights_only=True)
def enc():
  e=smp.encoders.get_encoder('resnet34',weights=None);e.load_state_dict(sd,strict=False) if 'fc.weight' not in sd else e.load_state_dict(dict(sd));return e
mu=torch.tensor([.485,.456,.406])[:,None,None];sg=torch.tensor([.229,.224,.225])[:,None,None]
XT=(torch.tensor(X).permute(0,3,1,2).float()/255-mu)/sg
XT=nn.functional.pad(XT,(0,21,0,21),mode='reflect')
y=L.copy();y[y=='B']='D';keep=(site!='bosila')&(y!='X');I=np.where(keep)[0];K='FSPD';Y=np.array([K.index(c) for c in y[I]])
G=site[I].copy();G[np.isin(G,['atimodel','atiother'])]='ati';gs=sorted(set(G));print(len(I),{s:int((G==s).sum()) for s in gs},np.bincount(Y))
sz=[int((G==s).sum()) for s in gs]
loo=[np.where(G==s)[0] for s in gs]
def rnd(seed):
  p=np.random.default_rng(seed).permutation(len(I));return np.split(p,np.cumsum(sz)[:-1])
def sc(p,m=None):
  m=np.ones(len(Y),bool) if m is None else m;return float((p[m]==Y[m]).mean()),float(f1_score(Y[m],p[m],average='macro',labels=range(4)))
def lin(A,folds):
  p=np.zeros(len(Y),int)
  for te in folds:
    tr=np.setdiff1d(np.arange(len(Y)),te);m=make_pipeline(StandardScaler(),LogisticRegression(C=CC,max_iter=3000,class_weight='balanced')).fit(A[I][tr],Y[tr]);p[te]=m.predict(A[I][te])
  return p
def low(e,x):
  return e.layer2(e.layer1(e.maxpool(e.relu(e.bn1(e.conv1(x))))))
def ft(folds,seed):
  """first half of the network stays fixed (cached for 8 turns/flips); second half (layer3, layer4) and the classifier are retrained"""
  p=np.zeros(len(Y),int);yt=torch.tensor(Y);Z=torch.load('low.pt')
  for te in folds:
    torch.manual_seed(seed);rg=np.random.default_rng(seed);tr=np.setdiff1d(np.arange(len(Y)),te)
    e=enc().eval();h=nn.Linear(512,4);d=nn.Dropout(.3);up=nn.Sequential(e.layer3,e.layer4).to(memory_format=torch.channels_last)
    w=torch.tensor(len(tr)/4/np.bincount(Y[tr],minlength=4)).float();E=12;n=len(tr)//16
    op=torch.optim.AdamW([{'params':up.parameters()},{'params':h.parameters()}],weight_decay=1e-2);sch=torch.optim.lr_scheduler.OneCycleLR(op,[2e-4,2e-3],total_steps=E*n)
    for ep in range(E):
      q=rg.permutation(tr)
      for k in range(n):
        b=q[k*16:k*16+16];x=Z[torch.tensor(rg.integers(8,size=16)),torch.tensor(b)].float().contiguous(memory_format=torch.channels_last)
        with torch.autocast('cpu',torch.bfloat16):l=h(d(up(x).mean((2,3))))
        loss=nn.functional.cross_entropy(l.float(),yt[b],weight=w,label_smoothing=.05);op.zero_grad();loss.backward();op.step();sch.step()
    with torch.no_grad():
      p[te]=sum(h(up(Z[v,torch.tensor(te)].float()).mean((2,3))).softmax(1) for v in range(8)).argmax(1).numpy()
    print('fold',len(te),round(time.time()-t),flush=True)
  return p
import os.path
t=time.time()
if sys.argv[2]=='cache':
  e=enc().eval();O=[]
  with torch.no_grad():
    for v in range(8):
      q=torch.rot90(XT[I],v%4,(2,3));q=q.flip(3) if v>3 else q
      with torch.autocast('cpu',torch.bfloat16):O.append(torch.cat([low(e,q[k:k+16]) for k in range(0,len(q),16)]).half())
  torch.save(torch.stack(O),'low.pt');print('cached',round(time.time()-t));sys.exit()
s=int(sys.argv[1]);t=time.time();mode=sys.argv[2];p=ft(loo if mode=='loo' else rnd(s),s);np.save(f'ft_{mode}_{s}.npy',p);print(mode,s,sc(p),round(time.time()-t))
