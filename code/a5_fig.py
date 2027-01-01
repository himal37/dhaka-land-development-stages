import json,numpy as np,matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
r=json.load(open('results.json'));S=r['shares']
nm={'atimodel':'Ati Model','bhawal':'Bhawal','atiother':'Ati, other parts','rupali':'Rupali City','newvision':'New Vision','safagreen':'Safa Green','silicon':'Silicon City'}
o=sorted(nm,key=lambda s:-(S[s]['D'][0]+S[s]['B'][0]))
st=[('F','Farm, green, water','#dcebfa'),('S','Sand fill, bare','#a3cdf5'),('P','Plots or roads laid out','#5b9fe8'),('D','Partly built','#2563b5'),('B','Built-up','#0d2f5e'),('X','Cannot tell','#c9c9c6')]
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'text.color':'#222','axes.labelcolor':'#555','xtick.color':'#555','ytick.color':'#222'})
f,(a,b)=plt.subplots(1,2,figsize=(13,5.6),gridspec_kw=dict(width_ratios=[1.75,1],wspace=.42))
for i,s in enumerate(o):
  x=0
  for c,l,h in st:
    v=100*S[s][c][0]
    if v>0:
      a.barh(i,v,left=x,color=h,edgecolor='white',lw=2,height=.66,label=None)
      if v>=8:a.text(x+v/2,i,f'{v:.0f}',ha='center',va='center',color='white' if c in 'DB' else '#222')
    x+=v
a.set_yticks(range(len(o)),[nm[s] for s in o]);a.invert_yaxis();a.set_xlim(0,100);a.set_xlabel('Share of 48 random squares (%)')
a.set_title('Stage of land development in each estate',loc='left',fontsize=12,pad=48,weight='bold')
a.legend([plt.Rectangle((0,0),1,1,color=h) for *_,h in st],[l for _,l,_ in st],ncol=3,loc='lower left',bbox_to_anchor=(-.01,1.0),frameon=False,fontsize=9,columnspacing=1.2,handlelength=1.1)
M=[('Colour and texture\nonly','colour'),('Ready-made network,\nnot retrained','frozen'),('Same network, partly\nretrained (one run)','finetune')]
for i,(l,k) in enumerate(M):
  u,v=100*r[k]['rnd'][0],100*r[k]['loo'][0];b.plot([u,v],[i,i],color='#bbb',lw=2,zorder=1)
  b.scatter(u,i,s=95,color='#8a8a86',edgecolor='white',lw=2,zorder=2,label='Squares from estates it has seen' if i==0 else None);b.scatter(v,i,s=95,color='#257de0',edgecolor='white',lw=2,zorder=3,label='Squares from an estate it has never seen' if i==0 else None)
  hi=u>=v;b.text(u+(1.6 if hi else -1.6),i,f'{u:.0f}',va='center',ha='left' if hi else 'right',color='#555');b.text(v-(1.6 if hi else -1.6),i,f'{v:.0f}',va='center',ha='right' if hi else 'left')
m=100*r['majority'][0];b.axvline(m,color='#999',lw=1);b.text(m+1,2.62,f'always guessing the commonest stage: {m:.0f}',fontsize=8.5,color='#555',va='center')
b.set_yticks(range(3),[l for l,_ in M]);b.set_ylim(2.8,-.5);b.set_xlim(30,100);b.set_xlabel('Squares given the right stage (%)');b.set_title('Can a model read the stage?',loc='left',fontsize=12,pad=48,weight='bold')
b.legend(loc='lower left',bbox_to_anchor=(-.02,1.0),frameon=False,fontsize=9,handletextpad=.3)
b.grid(axis='x',color='#eee');b.set_axisbelow(True)
for q in (a,b):
  for z in ('top','right','left'):q.spines[z].set_visible(False)
  q.spines['bottom'].set_color('#ccc');q.tick_params(length=0)
f.text(.01,-.03,'40 x 40 m squares at 15 cm pixels. Stage labels are unchecked drafts. A share of 48 squares is uncertain by up to about 14 points either way.\nThe model test uses 332 squares and four stages (built-up joined to partly built). Bosila is left out of both panels because only a small clip was used.',fontsize=8.5,color='#555',va='top')
f.savefig('fig_stages.png',dpi=160,bbox_inches='tight',facecolor='white')
