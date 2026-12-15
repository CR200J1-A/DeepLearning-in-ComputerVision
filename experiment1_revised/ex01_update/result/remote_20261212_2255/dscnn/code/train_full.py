"""CASIA-HWDB1.1 全类别训练：BasicCNN、SmallResNet 和深度可分离 CNN。

官方训练集按书写者划分训练/验证；以官方验证准确率和手写验证准确率的
加权平均选择权重。选好权重后才分别评估官方测试集及手写测试集。
运行：python train_full.py --models all --epochs 50
快速检查：python train_full.py --smoke --epochs 1 --models all
断点恢复：python train_full.py --resume 运行目录（自动读取该次配置）
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime
import json
import os
from pathlib import Path
import random
import struct
import time

import numpy as np
from PIL import Image, ImageOps
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / 'dataset' / 'CASIA-HWDB1.1'
HAND = ROOT / 'dataset' / 'handwritten'
HEADER = struct.Struct('<I2sHH')


def scan_files(paths):
    """构建 GNT 的随机读取索引，保留原始两字节类别，不导出百万张 PNG。"""
    files, offsets, widths, heights, tags = [], [], [], [], []
    for file_id, path in enumerate(paths):
        size = path.stat().st_size
        with path.open('rb') as f:
            offset = 0
            while offset < size:
                f.seek(offset)
                raw = f.read(HEADER.size)
                if len(raw) != HEADER.size:
                    raise ValueError(f'{path}: 偏移 {offset} 处的 GNT 头不完整')
                length, tag, width, height = HEADER.unpack(raw)
                if not width or not height or length != HEADER.size + width * height or offset + length > size:
                    raise ValueError(f'{path}: 偏移 {offset} 处的 GNT 数据损坏')
                files.append(file_id); offsets.append(offset + HEADER.size)
                widths.append(width); heights.append(height); tags.append(int.from_bytes(tag, 'big'))
                offset += length
        print(f'  已索引 {path.name} ({file_id + 1}/{len(paths)})', flush=True)
    return (np.asarray(files, dtype=np.uint16), np.asarray(offsets, dtype=np.int64),
            np.asarray(widths, dtype=np.uint16), np.asarray(heights, dtype=np.uint16),
            np.asarray(tags, dtype=np.uint16))


def cached_index(paths, cache_path):
    signature = [[str(p.resolve()), p.stat().st_size, p.stat().st_mtime_ns] for p in paths]
    if cache_path.exists():
        with np.load(cache_path, allow_pickle=False) as data:
            if json.loads(str(data['signature'].item())) == signature:
                print(f'读取索引缓存：{cache_path}', flush=True)
                return tuple(data[k] for k in ('file_id', 'offset', 'width', 'height', 'tag'))
    print(f'正在扫描 {len(paths)} 个 GNT 文件，首次运行需要一些时间……', flush=True)
    data = scan_files(paths)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    temp = cache_path.with_suffix('.tmp.npz')
    np.savez_compressed(temp, signature=json.dumps(signature), **dict(zip(('file_id', 'offset', 'width', 'height', 'tag'), data)))
    temp.replace(cache_path)
    return data


class Letterbox:
    def __init__(self, size): self.size = size
    def __call__(self, image):
        image = ImageOps.contain(image.convert('L'), (self.size, self.size))
        result = Image.new('L', (self.size, self.size), 255)
        result.paste(image, ((self.size - image.width) // 2, (self.size - image.height) // 2))
        return result


def make_transform(size, training):
    steps = [Letterbox(size)]
    if training:
        steps.append(transforms.RandomAffine(8, translate=(0.05, 0.05), scale=(0.95, 1.05), fill=255))
    return transforms.Compose(steps + [transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])


class GntDataset(Dataset):
    def __init__(self, paths, index, indices, tag_lookup, transform):
        self.paths, self.index, self.indices = paths, index, np.asarray(indices)
        self.tag_lookup, self.transform = tag_lookup, transform
        self._handles = {}
    def __len__(self): return len(self.indices)
    def __getitem__(self, idx):
        i = self.indices[idx]
        fi, offset, width, height, tag = (int(a[i]) for a in self.index)
        if fi not in self._handles: self._handles[fi] = self.paths[fi].open('rb')
        f = self._handles[fi]; f.seek(offset); pixels = f.read(width * height)
        if len(pixels) != width * height: raise IOError(f'{self.paths[fi]}: 像素数据不完整')
        image = Image.frombytes('L', (width, height), pixels)
        return self.transform(image), int(self.tag_lookup[tag])
    def __getstate__(self):
        state = self.__dict__.copy(); state['_handles'] = {}; return state
    def close(self):
        for f in self._handles.values(): f.close()
        self._handles.clear()


class HandwrittenDataset(Dataset):
    def __init__(self, directory, class_to_idx, transform):
        self.samples, self.skipped = [], Counter()
        self.transform = transform
        if directory.is_dir():
            for label_dir in sorted(p for p in directory.iterdir() if p.is_dir()):
                for image in sorted(label_dir.iterdir()):
                    if not image.is_file() or image.suffix.lower() not in ('.png', '.jpg', '.jpeg', '.bmp'): continue
                    if label_dir.name in class_to_idx: self.samples.append((image, class_to_idx[label_dir.name]))
                    else: self.skipped[label_dir.name] += 1
    def __len__(self): return len(self.samples)
    def __getitem__(self, idx):
        path, label = self.samples[idx]
        with Image.open(path) as img: image = self.transform(img)
        return image, label


def conv_block(ci, co):
    return nn.Sequential(nn.Conv2d(ci, co, 3, padding=1, bias=False), nn.BatchNorm2d(co), nn.ReLU(inplace=True),
                         nn.Conv2d(co, co, 3, padding=1, bias=False), nn.BatchNorm2d(co), nn.ReLU(inplace=True), nn.MaxPool2d(2))


class BasicCNN(nn.Module):
    def __init__(self, classes):
        super().__init__(); self.features = nn.Sequential(conv_block(1,32), conv_block(32,64), conv_block(64,128))
        self.classifier = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(.2), nn.Linear(128,classes))
    def forward(self,x): return self.classifier(self.features(x))


class Residual(nn.Module):
    def __init__(self, ci, co, stride):
        super().__init__(); self.body = nn.Sequential(nn.Conv2d(ci,co,3,stride,1,bias=False),nn.BatchNorm2d(co),nn.ReLU(inplace=True),nn.Conv2d(co,co,3,1,1,bias=False),nn.BatchNorm2d(co))
        self.shortcut = nn.Identity() if stride == 1 and ci == co else nn.Sequential(nn.AvgPool2d(2,2,ceil_mode=True),nn.Conv2d(ci,co,1,bias=False),nn.BatchNorm2d(co))
        self.relu=nn.ReLU(inplace=True)
    def forward(self,x): return self.relu(self.body(x)+self.shortcut(x))


class SmallResNet(nn.Module):
    def __init__(self, classes):
        super().__init__(); self.stem=nn.Sequential(nn.Conv2d(1,32,3,padding=1,bias=False),nn.BatchNorm2d(32),nn.ReLU(inplace=True))
        self.features=nn.Sequential(Residual(32,32,2),Residual(32,32,1),Residual(32,64,2),Residual(64,64,1),Residual(64,128,2),Residual(128,128,1))
        self.classifier=nn.Sequential(nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Dropout(.2),nn.Linear(128,classes))
    def forward(self,x): return self.classifier(self.features(self.stem(x)))


def separable_block(ci, co):
    return nn.Sequential(nn.Conv2d(ci,co,3,padding=1,bias=False),nn.BatchNorm2d(co),nn.ReLU(inplace=True),
                         nn.Conv2d(co,co,3,padding=1,groups=co,bias=False),nn.BatchNorm2d(co),nn.ReLU(inplace=True),
                         nn.Conv2d(co,co,1,bias=False),nn.BatchNorm2d(co),nn.ReLU(inplace=True),nn.MaxPool2d(2))


class DSCNN(nn.Module):
    def __init__(self, classes):
        super().__init__(); self.features=nn.Sequential(separable_block(1,32),separable_block(32,64),separable_block(64,128))
        self.classifier=nn.Sequential(nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Dropout(.2),nn.Linear(128,classes))
    def forward(self,x): return self.classifier(self.features(x))


def epoch(model, loader, device, optimizer=None):
    train = optimizer is not None; model.train(train)
    total = correct = 0; loss_sum = 0.0
    with torch.set_grad_enabled(train):
        for step,(images, labels) in enumerate(loader,1):
            images=images.to(device,non_blocking=True);labels=labels.to(device,non_blocking=True)
            if train: optimizer.zero_grad(set_to_none=True)
            outputs=model(images); loss=nn.functional.cross_entropy(outputs,labels)
            if train: loss.backward();optimizer.step()
            n=labels.size(0);total+=n;loss_sum+=loss.detach().item()*n;correct+=(outputs.argmax(1)==labels).sum().item()
            if train and (step==1 or step%500==0):
                print(f'{datetime.now():%F %T} batch {step}/{len(loader)} loss={loss_sum/total:.4f} acc={correct/total:.3%}',flush=True)
    if not total: raise ValueError('数据集为空，无法计算指标')
    return {'loss':loss_sum/total,'accuracy':correct/total,'correct':correct,'samples':total}


def write_json(path, data):
    tmp=path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2,default=str)+'\n',encoding='utf8')
    tmp.replace(path)


def save_atomic(data,path):
    tmp=path.with_suffix('.pt.tmp')
    torch.save(data,tmp)
    tmp.replace(path)


def run(args):
    random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
    device=torch.device(args.device if args.device else ('cuda' if torch.cuda.is_available() else 'cpu'))
    if device.type == 'cuda': torch.cuda.manual_seed_all(args.seed)
    train_paths=sorted((args.data/'train').glob('*.gnt'));test_paths=sorted((args.data/'test').glob('*.gnt'))
    if args.smoke: train_paths=train_paths[:3];test_paths=test_paths[:1]
    if len(train_paths)<2 or not test_paths: raise ValueError('需要至少两个官方训练书写者和一个官方测试 GNT 文件')
    if set(p.stem for p in train_paths) & set(p.stem for p in test_paths): raise ValueError('官方训练集和测试集书写者文件名重复')
    cache=ROOT/'dataset'/'index_full'; suffix='_smoke' if args.smoke else ''
    train_index=cached_index(train_paths,cache/f'train{suffix}.npz'); test_index=cached_index(test_paths,cache/f'test{suffix}.npz')
    tags=np.unique(train_index[4]); labels=[]
    for tag in tags:
        # GNT 中 ASCII 标签的第二个字节为 NUL，不属于实际字符。
        try: label=int(tag).to_bytes(2,'big').rstrip(b'\x00').decode('gb18030')
        except UnicodeDecodeError as e: raise ValueError(f'非法 GNT 字符编码 {int(tag):04x}') from e
        labels.append(label)
    if len(labels)!=len(set(labels)): raise ValueError('存在映射到同一字符的多个编码')
    # 官方 GNT 除 3755 个汉字外还包含符号；完整训练时不丢弃这些类别。
    if not args.smoke and len(labels)<3755: raise ValueError(f'官方训练集只有 {len(labels)} 类，请检查数据文件是否完整')
    class_to_idx={c:i for i,c in enumerate(labels)}
    lookup=np.full(65536,-1,dtype=np.int32);lookup[tags]=np.arange(len(tags))
    rng=random.Random(args.seed);val_count=max(1,round(len(train_paths)*args.val_ratio));val_files=set(rng.sample(range(len(train_paths)),val_count))
    if val_count>=len(train_paths): raise ValueError('验证集书写者比例过大')
    is_val=np.isin(train_index[0],list(val_files));train_ids=np.flatnonzero(~is_val);val_ids=np.flatnonzero(is_val)
    test_ids=np.flatnonzero(lookup[test_index[4]]>=0);unknown=len(test_index[4])-len(test_ids)
    if unknown and not args.smoke: raise ValueError(f'官方测试集中有 {unknown} 个训练集未知类别样本')
    if args.smoke:
        train_ids=train_ids[:args.smoke_samples];val_ids=val_ids[:args.smoke_samples];test_ids=test_ids[:args.smoke_samples]
    tf_train=make_transform(args.image_size,True);tf_eval=make_transform(args.image_size,False)
    train=GntDataset(train_paths,train_index,train_ids,lookup,tf_train);val=GntDataset(train_paths,train_index,val_ids,lookup,tf_eval)
    test=GntDataset(test_paths,test_index,test_ids,lookup,tf_eval)
    hw_val=HandwrittenDataset(args.handwritten/'validation'/'characters',class_to_idx,tf_eval)
    hw_test=HandwrittenDataset(args.handwritten/'test'/'characters',class_to_idx,tf_eval)
    if not hw_val: raise ValueError('手写验证集为空或没有 CASIA 覆盖的字类，无法按双验证集选模型')
    if not hw_test: raise ValueError('手写测试集为空或没有 CASIA 覆盖的字类')
    print(f'设备={device} 类别={len(labels)} 官方训练/验证/测试={len(train)}/{len(val)}/{len(test)} 手写验证/测试={len(hw_val)}/{len(hw_test)}',flush=True)
    print(f'手写验证/测试集中不属于 CASIA 类别的样本：{sum(hw_val.skipped.values())}/{sum(hw_test.skipped.values())}',flush=True)
    run_dir=args.resume or args.output / datetime.now().strftime('%Y%m%d_%H%M%S')
    if not args.resume:
        run_dir.mkdir(parents=True,exist_ok=False)
        write_json(run_dir/'config.json',vars(args))
    print(f'运行目录：{run_dir.resolve()}',flush=True)
    def loader(ds,shuffle=False):
        workers=args.workers if shuffle else (min(3,args.workers) if ds is val else 0)
        return DataLoader(ds,batch_size=args.batch_size,shuffle=shuffle,num_workers=workers,
                          pin_memory=device.type=='cuda',persistent_workers=workers>0)
    loaders={'train':loader(train,True),'val':loader(val),'test':loader(test),'hand_val':loader(hw_val),'hand_test':loader(hw_test)}
    write_json(run_dir/'data_split.json',{'class_to_idx':class_to_idx,'seed':args.seed,'val_ratio':args.val_ratio,'train_writers':[p.stem for i,p in enumerate(train_paths) if i not in val_files],'val_writers':[p.stem for i,p in enumerate(train_paths) if i in val_files],'test_writers':[p.stem for p in test_paths],'samples':{k:len(v.dataset) for k,v in loaders.items()},'handwritten_skipped':{'validation':dict(hw_val.skipped),'test':dict(hw_test.skipped)},'selection':{'official_weight':args.official_weight,'handwritten_weight':1-args.official_weight},'smoke':args.smoke})
    factories={'basic':BasicCNN,'resnet':SmallResNet,'dscnn':DSCNN};names=list(factories) if args.models==['all'] else args.models
    summaries={}
    for name in names:
        random.seed(args.seed);np.random.seed(args.seed);torch.manual_seed(args.seed)
        if device.type=='cuda':torch.cuda.manual_seed_all(args.seed)
        out=run_dir/name;out.mkdir(exist_ok=True)
        if args.resume and (out/'summary.json').exists():
            summaries[name]=json.loads((out/'summary.json').read_text(encoding='utf8'))
            continue
        model=factories[name](len(labels)).to(device)
        opt=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=args.weight_decay)
        scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=args.epochs,eta_min=args.lr*.01)
        best=-1.;history=[];elapsed=0.
        last=out/'last.pt'
        if args.resume and last.exists():
            state=torch.load(last,map_location='cpu',weights_only=True)
            if state['class_to_idx']!=class_to_idx: raise ValueError('类别表发生变化')
            model.load_state_dict(state['model'])
            opt.load_state_dict(state['optimizer'])
            scheduler.load_state_dict(state['scheduler'])
            history=state['history'];best=state['best'];elapsed=state['elapsed']
            torch.set_rng_state(state['rng'])
            if device.type=='cuda':torch.cuda.set_rng_state(state['cuda_rng'],device)
            write_json(out/'history.json',history)
            print(f'{name} 已恢复至第 {len(history)} 轮',flush=True)
        started=time.perf_counter()-elapsed
        for n in range(len(history)+1,args.epochs+1):
            print(f'{datetime.now():%F %T} {name} epoch {n}/{args.epochs} start',flush=True)
            begin=time.perf_counter()
            tr=epoch(model,loaders['train'],device,opt)
            train_seconds=time.perf_counter()-begin
            va=epoch(model,loaders['val'],device);hv=epoch(model,loaders['hand_val'],device)
            score=args.official_weight*va['accuracy']+(1-args.official_weight)*hv['accuracy']
            history.append({'epoch':n,'learning_rate':opt.param_groups[0]['lr'],'train':tr,'official_val':va,'handwritten_val':hv,'selection_score':score,
                            'train_minus_official_val_accuracy':tr['accuracy']-va['accuracy'],
                            'train_minus_handwritten_val_accuracy':tr['accuracy']-hv['accuracy']})
            if score>best:
                best=score;save_atomic({'model':name,'epoch':n,'class_to_idx':class_to_idx,'model_state_dict':model.state_dict(),'selection_score':score,'image_size':args.image_size},out/'best.pt')
            history[-1].update(train_seconds=train_seconds,epoch_seconds=time.perf_counter()-begin)
            scheduler.step()
            save_atomic(dict(epoch=n,class_to_idx=class_to_idx,model=model.state_dict(),optimizer=opt.state_dict(),
                             scheduler=scheduler.state_dict(),history=history,best=best,elapsed=time.perf_counter()-started,
                             rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(device) if device.type=='cuda' else None),last)
            write_json(out/'history.json',history)
            print(f'{name} epoch {n}/{args.epochs}: train={tr["accuracy"]:.3%} val={va["accuracy"]:.3%} handwritten_val={hv["accuracy"]:.3%} combined={score:.3%}',flush=True)
        checkpoint=torch.load(out/'best.pt',map_location='cpu',weights_only=True)
        summaries[name]={'best_epoch':checkpoint['epoch'],'best_selection_score':best,'parameters':sum(p.numel() for p in model.parameters()),'training_seconds':time.perf_counter()-started}
        write_json(out/'summary.json',summaries[name])
    # 三种网络都完成双验证集选择后，才确定最终模型并运行测试。
    winner=max(names,key=lambda name:summaries[name]['best_selection_score'])
    checkpoint=torch.load(run_dir/winner/'best.pt',map_location=device,weights_only=True)
    model=factories[winner](len(labels)).to(device);model.load_state_dict(checkpoint['model_state_dict'])
    official_test=epoch(model,loaders['test'],device);hand_test=epoch(model,loaders['hand_test'],device)
    result={'selected_model':winner,'models':summaries,'official_test':official_test,'handwritten_test':hand_test}
    write_json(run_dir/'summary.json',result)
    print(f'最终模型 {winner}: official_test={official_test["accuracy"]:.3%}, handwritten_test={hand_test["accuracy"]:.3%}',flush=True)
    for ds in (train,val,test): ds.close()
    print(f'结果：{run_dir.resolve()}')


def main():
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data',type=Path,default=DEFAULT_DATA);parser.add_argument('--handwritten',type=Path,default=HAND)
    parser.add_argument('--output',type=Path,default=ROOT/'result'/'full_casia')
    parser.add_argument('--models',nargs='+',choices=['all','basic','resnet','dscnn'],default=['all'])
    parser.add_argument('--epochs',type=int,default=50);parser.add_argument('--batch-size',type=int,default=128)
    parser.add_argument('--image-size',type=int,default=64);parser.add_argument('--workers',type=int,default=0)
    parser.add_argument('--lr',type=float,default=0.001);parser.add_argument('--weight-decay',type=float,default=0.0001)
    parser.add_argument('--val-ratio',type=float,default=0.15);parser.add_argument('--official-weight',type=float,default=0.5)
    parser.add_argument('--seed',type=int,default=42);parser.add_argument('--device',default=None)
    parser.add_argument('--smoke',action='store_true',help='仅使用少量书写者和样本验证流程，不代表完整实验')
    parser.add_argument('--smoke-samples',type=int,default=128)
    parser.add_argument('--resume',type=Path,help='从运行目录中最近完成的轮次恢复')
    args=parser.parse_args()
    if args.resume:
        folder=args.resume.resolve()
        config=json.loads((folder/'config.json').read_text(encoding='utf8'))
        for key in ('data','handwritten','output'):config[key]=Path(config[key])
        args=argparse.Namespace(**config)
        args.resume=folder
    if 'all' in args.models and args.models!=['all']: parser.error('all 不能与其他模型一起指定')
    if args.epochs<1 or args.batch_size<1 or args.image_size<8 or args.workers<0 or args.smoke_samples<1: parser.error('训练参数超出有效范围')
    if not 0<args.val_ratio<1 or not 0<=args.official_weight<=1 or args.lr<=0 or args.weight_decay<0: parser.error('比例或优化器参数无效')
    run(args)

if __name__=='__main__': main()
