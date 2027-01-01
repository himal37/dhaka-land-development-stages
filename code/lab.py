import json,numpy as np
from PIL import Image,ImageDraw,ImageFont
from collections import Counter,defaultdict
a="""F F F D D P P P D P D B F F D S D P D D P F P P
P D S S S B F P P P S P F D S D S P D D F F F D
F D F D D P P D D P P F P D D P S D S P D F S P
P B F F S S S D F F S B B D F P F B S B D F D S
D D D F B F S F F D F X P F P D D P P S F F P P
F P P P P D P S P F S P P S D F P S P P P B F F
P P D P P S D D F P D P F P S D D D F P P D D P
D P S F D P D D B S S S F F D F S D B S F S P X
P D P P F P P P S S S P D P F P P D P B B P P F
S D F F P F B P F F P F P X P P F F S F F D F P
F F F P P F P S P B F P F F B P D P S D B D P S
F S P F D P F P P P F P F P F F D P P F F S D P
S D P F P D D S S D P D B P P B P S D F S F D F
D B S P P F P X D P P P D P P P D D S D P S F D
S S P B D S D F F S D B D P P P F S P F B P F B""".split()
T=json.load(open('tiles.json'));o=json.load(open('order.json'))
assert len(a)==360==len(T)
L=[None]*360
for k,l in enumerate(a):L[o[k]]=l
json.dump(L,open('labels.json','w'))
c=defaultdict(Counter)
for t,l in zip(T,L):c[t['site']][l]+=1
for s in c:print(s,dict(c[s]))
# blind repeat: 72 squares, reshuffled, rotated 90
r=np.random.default_rng(99);ids=r.choice(360,72,replace=False).tolist();json.dump(ids,open('rep.json','w'))
X=np.load('tiles.npy',mmap_mode='r');f=ImageFont.load_default(24)
for p in range(3):
  im=Image.new('RGB',(6*270,4*270),'white');d=ImageDraw.Draw(im)
  for j in range(24):
    x,y=j%6*271,j//6*271;im.paste(Image.fromarray(np.rot90(X[ids[p*24+j]]).copy()),(x,y))
    d.rectangle([x,y,x+45,y+28],fill='black');d.text((x+3,y+1),str(p*24+j),fill='yellow',font=f)
  im.save(f'rep{p}.jpg',quality=88)
