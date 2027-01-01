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
P=dict(np.load('p_lin.npz'));res.update({k:v for k,v in json.load(open('res_lin.json')).items() if k not in res})
A1=[np.load(f'ft_loo_{s}.npy') for s in range(1)];A2=[np.load(f'ft_rnd_{s}.npy') for s in range(1)]
if 1:
  P['ft_loo']=np.array(A1);P['ft_rnd']=np.array(A2)
  res['finetune']=dict(loo=np.mean([sc(r) for r in A1],0).tolist(),loo_all=[sc(r) for r in A1],rnd=np.mean([sc(r) for r in A2],0).tolist(),rnd_all=[sc(r) for r in A2])
  res['per_site']={n:{g_:float(np.mean([(r[G==g_]==Y[G==g_]).mean() for r in np.atleast_2d(P[n])])) for g_ in gs} for n in P}
  res['cm']={n:np.mean([confusion_matrix(Y,r,labels=range(4)) for r in np.atleast_2d(P[n])],0).tolist() for n in P}
  # tile bootstrap (stratified by estate) for loo-rnd and loo
  rg=np.random.default_rng(1)
  for n in ('frozen','ft'):
    a=np.mean(np.atleast_2d(P[n+'_loo'])==Y,0);b=np.mean(np.atleast_2d(P[n+'_rnd'])==Y,0);B=[]
    for _ in range(4000):
      ix=np.concatenate([rg.choice(l,len(l)) for l in loo]);B.append((a[ix].mean(),b[ix].mean(),b[ix].mean()-a[ix].mean()))
    res['ci_'+n]=np.percentile(B,[2.5,97.5],axis=0).T.tolist()
  json.dump(res,open('results.json','w'),indent=1);np.savez('pred.npz',Y=Y,G=G,I=I,**P)
