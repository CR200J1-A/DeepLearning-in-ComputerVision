from pathlib import Path
import sys,json,argparse,random,time,hashlib
import numpy as np
import torch
from torch.utils.data import DataLoader,TensorDataset
from tqdm import tqdm
HERE=Path(__file__).resolve().parents[1];ROOT=HERE.parents[1];sys.path.insert(0,str(ROOT/'code'))
import train_full as tf
NAMES={'basic':tf.BasicCNN,'resnet':tf.SmallResNet,'dscnn':tf.DSCNN}

def configure(model,name,strategy):
    for p in model.parameters():p.requires_grad=False
    for p in model.classifier.parameters():p.requires_grad=True
    if strategy=='partial':
        modules=list(model.features.children())[-2:] if name=='resnet' else [model.features[-1]]
        for module in modules:
            for p in module.parameters():p.requires_grad=True
    if strategy=='full':
        for p in model.parameters():p.requires_grad=True
    head=list(model.classifier.parameters()); head_ids={id(p) for p in head}
    backbone=[p for p in model.parameters() if p.requires_grad and id(p) not in head_ids]
    groups=[{'params':head,'lr':1e-5 if strategy=='full' else 1e-4}]
    if backbone:groups.insert(0,{'params':backbone,'lr':1e-5})
    return groups

def freeze_bn(model):
    for m in model.modules():
        if isinstance(m,torch.nn.modules.batchnorm._BatchNorm) and not any(p.requires_grad for p in m.parameters()):m.eval()

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--model',choices=NAMES,required=True);ap.add_argument('--strategy',choices=['head','partial','full'],required=True);ap.add_argument('--smoke',action='store_true');ap.add_argument('--resume',action='store_true');ap.add_argument('--epochs',type=int,default=30);a=ap.parse_args()
    assert torch.cuda.is_available(),'CUDA is required';random.seed(42);np.random.seed(42);torch.manual_seed(42)
    root=ROOT/'result/remote_20261212_2255'/a.model/'result'/a.model/'20261212_230023';split=json.loads((root/'data_split.json').read_text(encoding='utf8')); mapping=split['class_to_idx'];ck=torch.load(root/a.model/'best.pt',map_location='cpu',weights_only=True);assert ck['class_to_idx']==mapping
    model=NAMES[a.model](len(mapping));model.load_state_dict(ck['model_state_dict'],strict=True);groups=configure(model,a.model,a.strategy);model.cuda();opt=torch.optim.AdamW(groups,weight_decay=1e-4)
    if a.smoke:
        model.train();freeze_bn(model);x=torch.rand(4,1,64,64,device='cuda');y=torch.randint(0,len(mapping),(4,),device='cuda');loss=torch.nn.functional.cross_entropy(model(x),y);loss.backward()
        assert all(p.grad is None for p in model.parameters() if not p.requires_grad)
        assert all(p.grad is not None for p in model.classifier.parameters() if p.requires_grad)
        opt.step();out=HERE/'results'/f'smoke_{a.model}_{a.strategy}.pt';torch.save({'model':model.state_dict(),'optimizer':opt.state_dict()},out);test=torch.load(out,map_location='cpu',weights_only=True);assert 'optimizer' in test
        print(f'SMOKE OK {a.model} {a.strategy}, trainable={sum(p.numel() for p in model.parameters() if p.requires_grad)}',flush=True);return
    trainroot=tf.HAND/'train'/'characters';manifest=tf.HAND/'train'/'provenance.json'
    if not trainroot.is_dir() or not manifest.is_file():raise SystemExit('STOP: independent target train/characters and train/provenance.json are required; validation/test cannot be used for training.')
    prov=json.loads(manifest.read_text(encoding='utf8'))
    if not prov.get('independent_pages_confirmed') or not prov.get('source_pages'):raise SystemExit('STOP: provenance must identify independent training pages and confirm separation from validation/test.')
    train=tf.HandwrittenDataset(trainroot,mapping,tf.make_transform(64,True));val=tf.HandwrittenDataset(tf.HAND/'validation/characters',mapping,tf.make_transform(64,False))
    if not train.samples or train.skipped:raise SystemExit('STOP: target training set empty or has labels outside source class mapping.')
    held=tf.HandwrittenDataset(tf.HAND/'test/characters',mapping,tf.make_transform(64,False))
    def hashes(ds):
        from PIL import Image
        h=set()
        for p,_ in ds.samples:
            with Image.open(p) as im:
                im=im.convert('L');h.add(hashlib.sha256(str(im.size).encode()+im.tobytes()).hexdigest())
        return h
    if hashes(train)&(hashes(val)|hashes(held)):raise SystemExit('STOP: target train shares exact grayscale images with validation/test.')
    loader=DataLoader(train,batch_size=32,shuffle=True,num_workers=0);vloader=DataLoader(val,batch_size=64,shuffle=False,num_workers=0)
    folder=HERE/'checkpoints'/a.model/a.strategy;folder.mkdir(parents=True,exist_ok=True);last=folder/'last.pt';best=-1.;start_epoch=0;bad=0;hist=[]
    if a.resume:
        state=torch.load(last,map_location='cpu',weights_only=False);model.load_state_dict(state['model']);opt.load_state_dict(state['optimizer']);start_epoch=state['epoch'];best=state['best'];bad=state['bad'];hist=state['history'];torch.set_rng_state(state['torch_rng']);torch.cuda.set_rng_state_all(state['cuda_rng']);random.setstate(state['python_rng']);np.random.set_state(state['numpy_rng'])
    for epoch in range(start_epoch,a.epochs):
        model.train();freeze_bn(model);loss_sum=hits=n=0;begin=time.perf_counter()
        for x,y in tqdm(loader,desc=f'{a.model} {a.strategy} epoch {epoch+1}',leave=False):
            x=x.cuda();y=y.cuda();opt.zero_grad(set_to_none=True);z=model(x);loss=torch.nn.functional.cross_entropy(z,y);loss.backward();opt.step();loss_sum+=loss.item()*len(y);hits+=(z.argmax(1)==y).sum().item();n+=len(y)
        model.eval();vsum=vhit=vn=0
        with torch.inference_mode():
            for x,y in vloader:
                x=x.cuda();y=y.cuda();z=model(x);vsum+=torch.nn.functional.cross_entropy(z,y,reduction='sum').item();vhit+=(z.argmax(1)==y).sum().item();vn+=len(y)
        score=vhit/vn;hist.append({'epoch':epoch+1,'train_loss':loss_sum/n,'train_accuracy':hits/n,'val_loss':vsum/vn,'val_accuracy':score,'seconds':time.perf_counter()-begin});improved=score>best
        if improved:best=score;bad=0
        else:bad+=1
        state={'model':model.state_dict(),'optimizer':opt.state_dict(),'epoch':epoch+1,'best':best,'bad':bad,'history':hist,'class_to_idx':mapping,'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all(),'python_rng':random.getstate(),'numpy_rng':np.random.get_state()};torch.save(state,last)
        if improved:torch.save(state,folder/'best.pt')
        (folder/'history.json').write_text(json.dumps(hist,indent=2),encoding='utf8');print(hist[-1],flush=True)
        if bad>=8:break
if __name__=='__main__':main()
