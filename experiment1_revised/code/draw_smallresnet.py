from pathlib import Path
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle, Circle, FancyArrowPatch
from matplotlib.transforms import Affine2D
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0, r'C:\Users\Jyi-Lenovo\.codex\skills\figure-skill')
from figure_style import apply_style
apply_style()
plt.rcParams.update({'svg.fonttype':'none','pdf.fonttype':42})
out=Path(__file__).resolve().parents[1]/'report'/'figures'
ink='#19252d'; colors=['#addbc9','#79c3a8','#75b9e2','#ef8d75']; gray='#f0f1f1'
fig,ax=plt.subplots(figsize=(10.5,5.5)); ax.set(xlim=(0,24),ylim=(0,10.6)); ax.axis('off')
ax.add_patch(Rectangle((.05,3.35),15.55,6.25,facecolor=gray,edgecolor='none'))
ax.text(.2,10,'Hierarchical feature extraction',fontsize=16.93,fontweight='bold',fontstyle='italic',color=ink)
ax.text(16.05,10,'Classification',fontsize=16.93,fontweight='bold',fontstyle='italic',color=ink)
def arrow(a,b,style='-|>',lw=1.1):
    ax.add_patch(FancyArrowPatch(a,b,arrowstyle=style,mutation_scale=10,lw=lw,color=ink))
def plane(x,y,w,h,color,layers=1):
    for i in range(layers-1,-1,-1):
        dx=i*.10
        ax.add_patch(Polygon([(x+dx,y),(x+w+dx,y+.5),(x+w+dx,y+h+.5),(x+dx,y+h)],facecolor=color,edgecolor='white' if layers>1 else 'none',lw=.7))
plane(.35,5.15,1.55,2.6,colors[0])
im=Image.new('L',(64,64),255); d=ImageDraw.Draw(im); font=ImageFont.truetype('C:/Windows/Fonts/simhei.ttf',58)
b=d.textbbox((0,0),'我',font=font); d.text(((64-b[2]+b[0])/2-b[0],(64-b[3]+b[1])/2-b[1]),'我',font=font,fill=5)
a=np.asarray(im)/255; rgba=np.zeros((64,64,4)); rgba[:,:,:3]=[.06,.29,.22]; rgba[:,:,3]=(1-a)*.72
trans=Affine2D().scale(1.55/64,2.6/64).skew_deg(0,np.degrees(np.arctan(.5/1.55))).translate(.35,5.15)+ax.transData
ax.imshow(rgba,origin='upper',extent=(0,64,0,64),transform=trans,aspect='auto',zorder=2)
ax.text(.38,8.35,'1 × 64 × 64',rotation=24,fontsize=13.55,color=ink)
arrow((2.05,6.65),(2.8,6.65))
plane(2.98,5.15,1.5,2.6,'#8fcfb6',3)

ax.text(3.85,4.6,'Stem',ha='center',va='top',fontsize=13.55,color=ink)
arrow((4.85,6.65),(5.6,6.65))
for x,col,label in [(5.8,colors[1],'32 × 32 × 32'),(8.75,colors[2],'64 × 16 × 16'),(11.7,colors[3],'128 × 8 × 8')]:
    plane(x,5.15,1.5,2.6,col,4)
    ax.text(x+.9,4.6,'Residual × 2',ha='center',va='top',fontsize=13.55,color=ink)
arrow((7.75,6.65),(8.55,6.65)); arrow((10.7,6.65),(11.5,6.65)); arrow((13.65,6.65),(15.05,6.65))
ax.text(14.36,7.05,'GAP',ha='center',fontsize=13.55,color=ink)
for i in range(10): ax.add_patch(Rectangle((15.25,5.25+i*.27),.25,.24,facecolor=['#526d7d','#81939d','#aab8be'][i%3],edgecolor='none'))

ax.text(15.38,4.7,'Flatten',ha='center',fontsize=13.55,color=ink)
arrow((15.85,6.65),(17.05,6.65)); ax.text(16.45,7.08,'Dropout',ha='center',fontsize=13.55,color=ink); 
xs=[17.45,20.35]; ys1=np.linspace(5.15,8.05,8); ys2=np.linspace(5.35,7.85,7)
for y in ys1:
    for z in ys2: ax.plot(xs,[y,z],color='#586d79',lw=.55,zorder=1)
for x,ys in zip(xs,[ys1,ys2]):
    for y in ys: ax.add_patch(Circle((x,y),.14,facecolor='white',edgecolor=ink,lw=1,zorder=3))
ax.text(xs[0],8.48,'128',ha='center',fontsize=13.55,color=ink);ax.text(xs[1],8.48,'3,926',ha='center',fontsize=13.55,color=ink)
ax.text(18.9,4.65,'Linear',ha='center',va='top',fontsize=13.55,color=ink)
arrow((20.65,6.65),(21.65,6.65));ax.add_patch(Rectangle((21.9,5.25),.3,2.8,facecolor='#899ba3',edgecolor='none'));ax.text(22.05,4.7,'Scores',ha='center',fontsize=13.55,color=ink)
# ConvNeXt-inspired block: a straight operator path and an orthogonal shortcut.
ax.text(.2,2.85,'Residual block',fontsize=13.55,fontweight='bold',fontstyle='italic',color=ink)
existing_artists = set(ax.get_children())
def block(x, width, label, color):
    ax.add_patch(Rectangle((x,1.35),width,.65,facecolor=color,edgecolor='white',lw=1))
    ax.text(x+width/2,1.675,label,ha='center',va='center',fontsize=13.55,color=ink)
ax.text(.3,1.62,'Input',fontsize=13.55,color=ink)
arrow((1.15,1.675),(2.0,1.675))
block(2.0,2.25,'3 × 3 Conv (s)','#91ceb8')
arrow((4.25,1.675),(4.6,1.675))
block(4.6,1.05,'BN','#b9d9e7')
arrow((5.65,1.675),(6.0,1.675))
block(6.0,1.2,'ReLU','#f2c4a9')
arrow((7.2,1.675),(7.55,1.675))
block(7.55,2.05,'3 × 3 Conv','#91ceb8')
arrow((9.6,1.675),(9.95,1.675))
block(9.95,1.05,'BN','#b9d9e7')
arrow((11.0,1.675),(13.05,1.675))
ax.add_patch(Circle((13.25,1.675),.19,facecolor='white',edgecolor=ink,lw=1.1))
ax.text(13.25,1.675,'+',ha='center',va='center',fontsize=13.55,color=ink)
arrow((13.45,1.675),(14.0,1.675))
block(14.0,1.2,'ReLU','#f2c4a9')
arrow((15.2,1.675),(16.0,1.675))
ax.text(16.1,1.62,'Output',fontsize=13.55,color=ink)
# The shortcut is identity at stride 1 and a projection at stride 2.
ax.plot([1.55,1.55,13.25],[1.675,.58,.58],color=ink,lw=1.1)
arrow((13.25,.58),(13.25,1.46))
ax.text(7.4,.80,'Identity / projection shortcut',ha='center',va='bottom',fontsize=13.55,color=ink)

# Expand the residual diagram across the available figure width.
for artist in set(ax.get_children()) - existing_artists:
    artist.set_transform(Affine2D().scale(1.33, 1) + ax.transData)
fig.subplots_adjust(left=.01,right=.99,bottom=.01,top=.98)
for ext in ('svg','pdf','png'): fig.savefig(out/f'smallresnet.{ext}',dpi=300,facecolor='white')
