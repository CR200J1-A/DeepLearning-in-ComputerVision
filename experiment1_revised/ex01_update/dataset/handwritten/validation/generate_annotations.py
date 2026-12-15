import json, math
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
p=Path(__file__).parent
im=Image.open(p/'validation_source.jpg').convert('RGB')
arr=np.asarray(im.convert('L'))
lines=json.loads((p/'lines.json').read_text(encoding='utf-8'))['shapes']
shapes=[]
for row,line in enumerate(lines):
    text=line['label']; (_,y1),(_,y2)=line['points']; y1=int(y1);y2=int(y2)
    ink=arr[y1:y2,55:1320]<170
    proj=ink.sum(axis=0); active=np.flatnonzero(proj)
    lo=int(active[0])+55; hi=int(active[-1])+56
    # Search boundaries with character-width priors and penalties for cutting ink.
    n=len(text); widths=np.array([0.35 if c in '，。、' else 1 for c in text]); unit=(hi-lo)/sum(widths)
    maxx=hi-lo; cost=np.full((n+1,maxx+1),np.inf); prev=np.full((n+1,maxx+1),-1,dtype=int); cost[0,0]=0
    for i in range(n):
        target=widths[i]*unit
        for x in np.flatnonzero(np.isfinite(cost[i])):
            for w in range(max(5,int(target*.45)),min(int(target*1.65)+1,maxx-x+1)):
                end=x+w
                boundary=0 if end==maxx else float(proj[min(len(proj)-1,lo-55+end)])
                val=cost[i,x]+((w-target)/unit)**2*6+boundary*1.4
                if val<cost[i+1,end]: cost[i+1,end]=val;prev[i+1,end]=x
    if not np.isfinite(cost[n,maxx]): raise RuntimeError(f'row {row+1}')
    cuts=[maxx]; x=maxx
    for i in range(n,0,-1): x=prev[i,x];cuts.append(x)
    cuts=cuts[::-1]
    for i,c in enumerate(text):
        x1=lo+cuts[i];x2=lo+cuts[i+1]; cell=arr[y1:y2,x1:x2]<170
        yy,xx=np.where(cell)
        if not len(xx): continue
        box=[int(x1+xx.min()),int(y1+yy.min()),int(x1+xx.max()+1),int(y1+yy.max()+1)]
        shapes.append(dict(label=c,points=[[box[0],box[1]],[box[2],box[3]]],group_id=row+1,description='',shape_type='rectangle',flags={}))
out={'version':'5.5.0','flags':{},'shapes':shapes,'imagePath':'validation_source.jpg','imageData':None,'imageHeight':im.height,'imageWidth':im.width}
(p/'validation_source.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
# Draw character boxes and transcriptions in the space immediately above each glyph.
vis=im.copy(); d=ImageDraw.Draw(vis); font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',15)
for s in shapes:
    (x1,y1),(x2,y2)=s['points']; d.rectangle((x1,y1,x2,y2),outline=(225,25,25),width=1)
    d.text((x1,max(0,y1-16)),s['label'],font=font,fill=(0,90,230),stroke_width=1,stroke_fill='white')
vis.save(p/'validation_annotated.jpg',quality=95)
print('characters:',len(shapes),'lines:',len(lines))
