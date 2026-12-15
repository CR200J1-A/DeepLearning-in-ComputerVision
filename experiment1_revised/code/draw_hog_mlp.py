from pathlib import Path
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Circle, FancyArrowPatch, Rectangle
from matplotlib.transforms import Affine2D
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0, r'C:\Users\Jyi-Lenovo\.codex\skills\figure-skill')
from figure_style import apply_style
apply_style()
plt.rcParams.update({'svg.fonttype':'none','pdf.fonttype':42})
root=Path(__file__).resolve().parents[1]
out=root/'report'/'figures'
ink='#19252d'; green='#a9d9c5'; blue='#76b9df'; coral='#ee8b73'
fig,ax=plt.subplots(figsize=(10,4.15))
ax.set(xlim=(0,20),ylim=(0,8.3)); ax.axis('off')
ax.add_patch(Rectangle((0.08,.3),12.1,7.25,facecolor='#f0f1f1',edgecolor='none'))
ax.text(.2,7.86,'Handcrafted feature extraction',fontsize=16.4,fontweight='bold',fontstyle='italic',color=ink)
ax.text(12.0,7.86,'Classification',fontsize=16.4,fontweight='bold',fontstyle='italic',color=ink)
# Draw the same example character for input and HOG visualization.
im=Image.new('L',(64,64),255)
d=ImageDraw.Draw(im)
font=ImageFont.truetype('C:/Windows/Fonts/simhei.ttf',58)
bb=d.textbbox((0,0),'我',font=font)
d.text(((64-(bb[2]-bb[0]))/2-bb[0],(64-(bb[3]-bb[1]))/2-bb[1]),'我',font=font,fill=10)
a=np.asarray(im)/255.
def plane(x,y,w,h,color,kind):
    verts=[(x,y),(x+w,y+.65),(x+w,y+h+.65),(x,y+h)]
    ax.add_patch(Polygon(verts,closed=True,facecolor=color,edgecolor='none'))
    trans=Affine2D().scale(w/64,h/64).skew_deg(0, np.degrees(np.arctan(.65/w))).translate(x,y)+ax.transData
    if kind=='input':
        rgba=np.zeros((64,64,4)); rgba[:,:,:3]=[.07,.30,.23]; rgba[:,:,3]=(1-a)*.72
        ax.imshow(rgba,origin='upper',extent=(0,64,0,64),transform=trans,interpolation='bilinear',aspect='auto',zorder=2)
    else:
        gy,gx=np.gradient(1-a)
        mag=np.hypot(gx,gy); ori=np.mod(np.arctan2(gy,gx),np.pi)
        for cy in range(8):
            for cx in range(8):
                m=mag[cy*8:(cy+1)*8,cx*8:(cx+1)*8]; o=ori[cy*8:(cy+1)*8,cx*8:(cx+1)*8]
                bins=np.histogram(o,bins=9,range=(0,np.pi),weights=m)[0]
                if bins.max()==0: continue
                for k in np.argsort(bins)[-3:]:
                    if bins[k]<bins.max()*.2: continue
                    angle=(k+.5)*np.pi/9; length=3.1*bins[k]/bins.max()
                    px=cx*8+4; py=64-(cy*8+4)
                    ax.plot([px-length*np.cos(angle),px+length*np.cos(angle)],[py+length*np.sin(angle),py-length*np.sin(angle)],transform=trans,color='#185276',lw=.55,alpha=.8)

def arrow(x1,x2,y):
    ax.add_patch(FancyArrowPatch((x1,y),(x2,y),arrowstyle='-|>',mutation_scale=12,lw=1.4,color=ink))
plane(.4,2.65,2.1,3.25,green,'input')
ax.text(.55,6.5,'1 × 64 × 64',fontsize=13.1,rotation=26,color=ink)
arrow(2.75,3.5,4.25)
plane(3.75,2.65,2.1,3.25,blue,'hog')

ax.text(4.8,1.9,'Gradient\nhistograms',ha='center',va='top',fontsize=13.1,color=ink,linespacing=1.3)
ax.text(1.42,1.9,'Grayscale\nimage',ha='center',va='top',fontsize=13.1,color=ink,linespacing=1.3)
arrow(6.1,6.9,4.25)
# Stacked blocks illustrate overlapping 2x2-cell normalization.
for i in range(4,0,-1):
    ax.add_patch(Polygon([(7.17+i*.1,2.95),(8.55+i*.1,3.38),(8.55+i*.1,5.62),(7.17+i*.1,5.19)],facecolor=coral,edgecolor='white',lw=.8))

ax.text(8.05,1.9,'Block\nnormalization',ha='center',va='top',fontsize=13.1,color=ink,linespacing=1.3)
arrow(9.2,9.95,4.25)
for i in range(13): ax.add_patch(Rectangle((10.2,2.68+i*.24),.36,.21,facecolor=['#546f80','#81939d','#a7b6bd'][i%3],edgecolor='none'))
ax.text(10.38,6.3,'1,764',fontsize=13.1,ha='center',color=ink)
ax.text(10.38,1.9,'HOG\nvector',ha='center',va='top',fontsize=13.1,color=ink,linespacing=1.3)
arrow(10.8,11.65,4.25)
# Abstract circles represent layers; numeric labels specify actual widths.
xs=[12,14.05,16.1,18.15]; counts=[8,7,6,7]
ys=[np.linspace(2.75,5.75,n) for n in counts]
for j in range(3):
    for yy in ys[j]:
        for zz in ys[j+1]: ax.plot([xs[j],xs[j+1]],[yy,zz],color='#586d79',lw=.48,zorder=1)
for x,arr in zip(xs,ys):
    for y in arr: ax.add_patch(Circle((x,y),.15,facecolor='white',edgecolor=ink,lw=1,zorder=3))
for x,s in zip(xs,['1,764','256','128','3,926']): ax.text(x,6.35,s,ha='center',fontsize=13.1,color=ink)
for x,s in zip(xs,['Input','Hidden 1','Hidden 2','Output']): ax.text(x,2.22,s,ha='center',fontsize=13.1,color=ink)
arrow(18.4,19.05,4.25)
ax.add_patch(Rectangle((19.25,2.75),.32,3,facecolor='#899ba3',edgecolor='none'))
ax.text(19.41,2.22,'Scores',ha='center',fontsize=13.1,color=ink)

fig.subplots_adjust(left=.01,right=.99,bottom=.03,top=.98)
for ext in ('svg','pdf','png'):
    fig.savefig(out/f'hog_mlp.{ext}',dpi=300,facecolor='white')

