"""Plot full HOG history and summarize paired test predictions."""
from pathlib import Path
import sys,json
import numpy as np
from collections import Counter
from hog_features import ROOT,OUT,SPLIT
import matplotlib.pyplot as plt

sys.path.insert(0,str(Path.home()/'.codex/skills/figure-skill'))
try:
    from figure_style import apply_style
    apply_style()
except ImportError:
    plt.rcParams.update({'font.family':'serif','font.size':8,'svg.fonttype':'none'})
history=json.loads((OUT/'history.json').read_text())
summary=json.loads((OUT/'summary.json').read_text())
assert len(history)==summary['epochs']
epoch=max(history,key=lambda row:row['selection_score'])['epoch']
assert epoch==summary['best_epoch']
print(history[epoch-1])
fig,(left,right)=plt.subplots(1,2,figsize=(6,1.94))
fig.subplots_adjust(left=.085,right=.988,bottom=.22,top=.81,wspace=.29)
for ax,key,label,scale in [(left,'loss','Cross-entropy',1),(right,'accuracy','Accuracy (%)',100)]:
    for src,name,c,ls in [('train','Train','#394557','-'),('official_val','CASIA validation','#0072B2','--'),('handwritten_val','Handwriting validation','#C65113','-')]:
        ax.plot([r['epoch'] for r in history],[scale*r[src][key] for r in history],color=c,lw=1.15,ls=ls,label=name)
    ax.set(xlim=(1,50),xticks=[1,10,20,30,40,50],xlabel='Epoch',ylabel=label)
    ax.axvline(epoch,color='#777777',lw=.8,ls=':')
    ax.tick_params(length=2,pad=2)
    ax.spines[['top','right']].set_visible(False)
    ax.set_ylim(bottom=0)
right.set_ylim(0,90)
right.text(epoch-1 if epoch>32 else epoch+1,8,'Epoch '+str(epoch),ha='right' if epoch>32 else 'left')
fig.legend(*left.get_legend_handles_labels(),ncol=3,loc='upper center',frameon=False,borderaxespad=0)
fig.savefig(OUT/'hog_history.svg',bbox_inches='tight',pad_inches=.03)
classes=list(json.loads(SPLIT.read_text(encoding='utf8'))['class_to_idx'])
results={}
for part in ['test','hand_test']:
    h=np.load(OUT/(part+'.npz'))
    b=np.load(OUT/('basic_'+part+'.npz'))
    y=h['labels']
    assert np.array_equal(y,b['labels'])
    a=h['predictions'][:,0]
    c=b['predictions'][:,0]
    errors=Counter((classes[i],classes[j]) for i,j in zip(y,a) if i!=j)
    entry={'both_correct':int(((a==y)&(c==y)).sum()),'only_basic':int(((a!=y)&(c==y)).sum()),
           'only_hog':int(((a==y)&(c!=y)).sum()),'both_wrong':int(((a!=y)&(c!=y)).sum()),
           'common_hog_errors':errors.most_common(12)}
    print(part,entry)
    results[part]=entry
(OUT/'paired_errors.json').write_text(json.dumps(results,indent=2,ensure_ascii=False),encoding='utf8')
