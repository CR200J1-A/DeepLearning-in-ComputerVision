"""Rebuild BasicCNN section 3.2.2 from saved predictions, history and checkpoint."""
from pathlib import Path
import sys,json,time
import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from train_full import ROOT, HAND, BasicCNN, HandwrittenDataset, make_transform
sys.path.insert(0,str(Path.home()/'.codex/skills/figure-skill'))
try:
    from figure_style import apply_style
    apply_style()
except ImportError:
    plt.rcParams.update({'font.family':'serif','font.size':8,'svg.fonttype':'none'})
run=ROOT/'result/remote_20261212_2255/basic/result/basic/20261212_230023/basic'
figs=ROOT/'report/figures'
out=ROOT/'result/basic_remote_analysis'
out.mkdir(exist_ok=True)
hist=json.loads((run/'history.json').read_text())
ck=torch.load(run/'best.pt',map_location='cpu',weights_only=True)
classes=ck['class_to_idx']
chars=list(classes)
epoch=ck['epoch']
assert epoch==max(hist,key=lambda r:r['selection_score'])['epoch']==15
model=BasicCNN(len(classes))
model.load_state_dict(ck['model_state_dict'])
model.eval()
ds=HandwrittenDataset(HAND/'test/characters',classes,make_transform(64,False))
x=torch.stack([ds[i][0] for i in range(len(ds))])
def read(name):
    data=np.load(ROOT/'result/basic_remote_analysis'/('basic_'+name+'.npz'))
    return data['labels'],data['predictions']
y,p=read('test')
t,q=read('hand_test')
assert np.array_equal(t,[v for _,v in ds.samples])
torch.set_num_threads(4)
with torch.inference_mode():
    assert np.array_equal(model(x).argmax(1).numpy(),q[:,0])
    chosen=[next(i for i in range(len(t)) if t[i]==classes[c] and q[i,0]==t[i]) for c in '铁运站']
    z=x[chosen]
    maps=[z[:,0].numpy()]
    channels=[]
    for layer in model.features:
        z=layer(z)
        k=z.flatten(2).std(2).argmax(1)
        channels.append(k.tolist())
        maps.append(z[range(len(k)),k].numpy())
    device='cuda' if torch.cuda.is_available() else 'cpu'
    model.to(device)
    data=x.to(device)
    def sync():
        if device=='cuda':torch.cuda.synchronize()
    for i in range(100):model(data[i:i+1])
    sync()
    ms=[]
    for i in range(1000):
        j=i%len(data)
        item=data[j:j+1]
        start=time.perf_counter_ns()
        model(item)
        sync()
        ms.append((time.perf_counter_ns()-start)/1e6)
n=len(chars)
cm=np.bincount(y*n+p[:,0],minlength=n*n).reshape(n,n)
a=cm.sum(1);b=cm.sum(0);hit=cm.diagonal()
stats=dict(device=torch.cuda.get_device_name() if device=='cuda' else device,
           mean_ms=np.mean(ms),median_ms=np.median(ms),p95_ms=np.percentile(ms,95),
           precision=np.mean(hit/np.maximum(b,1)),recall=np.mean(hit/a),f1=np.mean(2*hit/(a+b)),
           channels=channels,examples=chosen,rank2=int((q[:,1]==t).sum()))
print(stats)
(out/'metrics.json').write_text(json.dumps(stats,indent=2),encoding='utf8')
np.save(out/'latency_ms.npy',ms)
fig,axes=plt.subplots(1,2,figsize=(6,2.05))
fig.subplots_adjust(left=.08,right=.985,bottom=.21,top=.82,wspace=.31)
for ax,key,label in zip(axes,['loss','accuracy'],['Cross-entropy','Accuracy (%)']):
    for field,name,c,ls in [('train','Train','#374659','-'),('official_val','CASIA validation','#0072B2','--'),('handwritten_val','Handwriting validation','#C65113','-')]:
        ax.plot([r['epoch'] for r in hist],[r[field][key]*(100 if key=='accuracy' else 1) for r in hist],lw=1.15,color=c,ls=ls,label=name)
    ax.axvline(epoch,ls=':',lw=.9,color='#585858')
    ax.text(15.5,0.84 if key=='loss' else .17,'Epoch 15',transform=ax.get_xaxis_transform(),ha='right')
    ax.set(xlabel='Epoch',ylabel=label,xlim=(1,len(hist)),xticks=[1,10,20,30,40,50],ylim=(0,5 if key=='loss' else 100))
    ax.spines[['top','right']].set_visible(False)
fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',ncol=3,frameon=False,borderaxespad=0)
fig.savefig(figs/'basic_history.svg',bbox_inches='tight',pad_inches=.03)
fig,axes=plt.subplots(3,4,figsize=(3.95,2.75))
fig.subplots_adjust(wspace=.06,hspace=.08)
for col,title in enumerate(['Input','Block 1','Block 2','Block 3']):
    axes[0,col].set_title(title,fontsize=8,pad=4)
    for row in range(3):
        ax=axes[row,col]
        ax.imshow(maps[col][row],cmap='gray' if col==0 else 'viridis',interpolation='nearest')
        ax.axis('off')
fig.savefig(figs/'basic_maps.png',dpi=420,bbox_inches='tight',pad_inches=.03)
ids=[classes[c] for c in '末未晴睛没设已己']
sub=np.column_stack([cm[np.ix_(ids,ids)],a[ids]-cm[np.ix_(ids,ids)].sum(1)])
print(sub,a[ids])
font=FontProperties(family='SimSun',size=9)
fig,ax=plt.subplots(figsize=(3.95,2.65))
ax.imshow(sub,cmap='Blues',vmin=0,vmax=60,aspect='auto')
for (i,j),v in np.ndenumerate(sub):
    if v:ax.text(j,i,str(v),ha='center',va='center',color='white' if v>=32 else '#193655',fontsize=8)
ax.set_xticks(range(9),list('末未晴睛没设已己')+['其他'],fontproperties=font)
ax.set_yticks(range(8),list('末未晴睛没设已己'),fontproperties=font)
ax.tick_params(length=0,pad=3)
for sp in ax.spines.values():sp.set_visible(False)
fig.savefig(figs/'basic_local_cm.png',dpi=420,bbox_inches='tight',pad_inches=.03)
for i in [6,16,136,146,22,275]:
    print(ds.samples[i][0].name,chars[t[i]],chars[q[i,0]])
