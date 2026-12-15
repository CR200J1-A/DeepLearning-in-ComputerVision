"""Full 3926-class HOG baseline. Run hog_features.py before this file."""
import json
import time
import numpy as np
import torch
from torch import nn
from hog_features import CACHE, OUT, SPLIT

DEVICE='cuda' if torch.cuda.is_available() else 'cpu'
BATCH=2048
EPOCHS=50

def data(part,device='cpu'):
    x=np.load(CACHE/(part+'.npy'),mmap_mode='c')
    y=np.load(CACHE/(part+'_labels.npy'))
    assert x.shape==(len(y),1764)
    return torch.from_numpy(x).to(device),torch.from_numpy(y).to(device)

def classifier(classes):
    return nn.Sequential(nn.Linear(1764,256),nn.BatchNorm1d(256),nn.ReLU(),nn.Dropout(.3),
                         nn.Linear(256,128),nn.BatchNorm1d(128),nn.ReLU(),nn.Dropout(.2),
                         nn.Linear(128,classes))

@torch.no_grad()
def evaluate(model,ds,save=None):
    model.eval()
    x,y=ds
    preds=[]
    loss=torch.zeros((),device=DEVICE,dtype=torch.float64)
    for a,b in zip(x.split(BATCH),y.split(BATCH)):
        z=model(a.to(DEVICE).float())
        loss+=nn.functional.cross_entropy(z,b.to(DEVICE),reduction='sum')
        preds.append(z.topk(5).indices)
    p=torch.cat(preds).cpu()
    hit=p==y.cpu()[:,None]
    if save:
        np.savez_compressed(OUT/(save+'.npz'),labels=y.cpu().numpy(),predictions=p.numpy())
    return dict(samples=len(y),correct=int(hit[:,0].sum()),loss=loss.item()/len(y),
                accuracy=int(hit[:,0].sum())/len(y),top5=int(hit.sum())/len(y))

def main():
    torch.manual_seed(42)
    torch.set_float32_matmul_precision('high')
    split=json.loads(SPLIT.read_text(encoding='utf8'))
    classes=split['class_to_idx']
    model=classifier(len(classes)).to(DEVICE)
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001,fused=DEVICE=='cuda')
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,EPOCHS,eta_min=1e-5)
    resident=DEVICE=='cuda' and torch.cuda.mem_get_info()[0]>3500*2**20
    x,y=data('train',DEVICE if resident else 'cpu')
    va,hv=data('val'),data('hand_val')
    print('device',DEVICE,'resident',resident,len(y),flush=True)
    best=-1
    history=[]
    start=time.perf_counter()
    for epoch in range(1,EPOCHS+1):
        model.train()
        loss_sum=torch.zeros((),device=DEVICE,dtype=torch.float64)
        hits=torch.zeros((),device=DEVICE,dtype=torch.long)
        for idx in torch.randperm(len(y),device=y.device).split(BATCH):
            a=x.index_select(0,idx).to(DEVICE).float()
            b=y[idx].to(DEVICE)
            opt.zero_grad(set_to_none=True)
            z=model(a)
            loss=nn.functional.cross_entropy(z,b)
            loss.backward()
            opt.step()
            loss_sum+=loss.detach()*len(idx)
            hits+=(z.detach().argmax(1)==b).sum()
        v=evaluate(model,va)
        h=evaluate(model,hv)
        score=(v['accuracy']+h['accuracy'])/2
        row=dict(epoch=epoch,lr=opt.param_groups[0]['lr'],train=dict(loss=loss_sum.item()/len(y),
                 accuracy=hits.item()/len(y)),official_val=v,handwritten_val=h,selection_score=score)
        history.append(row)
        if score>best:
            best=score
            torch.save(dict(model_state_dict=model.state_dict(),epoch=epoch,class_to_idx=classes,
                            selection_score=score),OUT/'best.pt')
        (OUT/'history.json').write_text(json.dumps(history,indent=2),encoding='utf8')
        sched.step()
        print(epoch,round(time.perf_counter()-start,2),row['train']['accuracy'],v['accuracy'],h['accuracy'],score,flush=True)
    seconds=time.perf_counter()-start
    del x,y
    check=torch.load(OUT/'best.pt',map_location=DEVICE,weights_only=True)
    model.load_state_dict(check['model_state_dict'])
    summary=dict(best_epoch=check['epoch'],selection_score=best,epochs=EPOCHS,batch=BATCH,
                 params=sum(p.numel() for p in model.parameters()),training_seconds=seconds,
                 official_test=evaluate(model,data('test'),'test'),
                 handwritten_test=evaluate(model,data('hand_test'),'hand_test'))
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
    print(summary)

if __name__=='__main__':main()
