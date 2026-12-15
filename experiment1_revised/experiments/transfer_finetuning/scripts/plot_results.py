import json
from pathlib import Path
import matplotlib.pyplot as plt
HERE=Path(__file__).resolve().parents[1]
d=json.loads((HERE/'results/summary.json').read_text(encoding='utf8'));names=['basic','resnet','dscnn'];labels=['BasicCNN','SmallResNet','DS-CNN']
plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','DejaVu Serif'],'font.size':10,'pdf.fonttype':42,'svg.fonttype':'none'})
fig,ax=plt.subplots(figsize=(6.5,3.6));x=list(range(3));w=.25
for i,(field,col,title) in enumerate([('source_test','#83bda7','Source test (prior remote)'),('target_validation','#78add4','Target validation'),('target_test','#e4977f','Target test')]):
    vals=[d[n][field]['accuracy' if field=='source_test' else 'top1']*100 for n in names]; bars=ax.bar([v+(i-1)*w for v in x],vals,w,label=title,color=col)
    ax.bar_label(bars,fmt='%.1f',fontsize=8,padding=2)
ax.set_xticks(x,labels);ax.set_ylim(0,106);ax.set_ylabel('Top-1 accuracy (%)');ax.legend(frameon=False,ncol=3,fontsize=8,loc='upper center');ax.spines[['top','right']].set_visible(False);fig.tight_layout();
for ext in ['png','svg','pdf']:fig.savefig(HERE/'figures'/f'baseline_domain_comparison.{ext}',dpi=300)
