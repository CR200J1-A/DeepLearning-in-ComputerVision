from pathlib import Path
import csv,sys,json,time
from collections import defaultdict
import numpy as np
import torch
from torch.utils.data import DataLoader
HERE=Path(__file__).resolve().parents[1];ROOT=HERE.parents[1];sys.path.insert(0,str(ROOT/'code'))
import train_full as tf
R=ROOT/'result/remote_20261212_2255'
MODELS={'basic':tf.BasicCNN,'resnet':tf.SmallResNet,'dscnn':tf.DSCNN}

def main():
    assert torch.cuda.is_available(), 'CUDA unavailable; no CPU fallback for this run'
    device=torch.device('cuda');torch.manual_seed(42)
    split=json.loads((R/'basic/result/basic/20261212_230023/data_split.json').read_text(encoding='utf8'));mapping=split['class_to_idx'];reverse={v:k for k,v in mapping.items()}
    summary={}; csv_rows=[]; per=[]
    for name,ctor in MODELS.items():
        base=R/name/'result'/name/'20261212_230023';ck=torch.load(base/name/'best.pt',map_location='cpu',weights_only=True)
        assert ck['class_to_idx']==mapping
        model=ctor(len(mapping));model.load_state_dict(ck['model_state_dict'],strict=True);model.to(device).eval()
        old=json.loads((base/'summary.json').read_text(encoding='utf8'))
        torch.cuda.reset_peak_memory_stats(); info={'model':name,'strategy':'source_only','epoch':ck['epoch'],'checkpoint':str(base/name/'best.pt'),'params':sum(p.numel() for p in model.parameters()),'source_test':old['official_test'],'source_test_provenance':'prior official selected-checkpoint evaluation on remote server','target_test_used_in_checkpoint_selection':False,'target_validation_used_in_source_checkpoint_selection':True}
        with torch.inference_mode():
            dummy=torch.zeros((1,1,64,64),device=device)
            for _ in range(15): model(dummy)
            torch.cuda.synchronize();times=[]
            for _ in range(100):
                start=time.perf_counter();model(dummy);torch.cuda.synchronize();times.append((time.perf_counter()-start)*1000)
            info['latency_ms_batch1_gpu_model_only_mean']=float(np.mean(times));info['latency_ms_batch1_p95']=float(np.percentile(times,95))
            for splitname in ['validation','test']:
                ds=tf.HandwrittenDataset(tf.HAND/splitname/'characters',mapping,tf.make_transform(64,False))
                loader=DataLoader(ds,batch_size=64,shuffle=False,num_workers=0,pin_memory=True)
                ys=[];ps=[];loss=0.
                for x,y in loader:
                    ydev=y.to(device);z=model(x.to(device,non_blocking=True));loss+=torch.nn.functional.cross_entropy(z,ydev,reduction='sum').item();ys.append(y.numpy());ps.append(z.topk(5,dim=1).indices.cpu().numpy())
                y=np.concatenate(ys);p=np.concatenate(ps);hit=p==y[:,None];n=len(y);counts=np.bincount(y,minlength=len(mapping));good=np.bincount(y[hit[:,0]],minlength=len(mapping));present=counts>0
                val={'n':n,'correct':int(hit[:,0].sum()),'top1':float(hit[:,0].mean()),'top5':float(hit.any(1).mean()),'macro_accuracy_present_classes':float((good[present]/counts[present]).mean()),'loss':loss/n,'classes_present':int(present.sum())}
                info['target_'+splitname]=val
                np.savez_compressed(HERE/'results'/f'{name}_target_{splitname}_predictions.npz',labels=y,predictions=p)
                for i in np.where(present)[0]:per.append([name,splitname,reverse[i],int(counts[i]),int(good[i]),float(good[i]/counts[i])])
                print(name,splitname,json.dumps(val),flush=True)
        info['peak_cuda_memory_mb']=round(torch.cuda.max_memory_allocated()/2**20,2); summary[name]=info
        csv_rows.append([name,ck['epoch'],info['params'],old['official_test']['accuracy'],info['target_validation']['top1'],info['target_test']['top1'],info['target_test']['top5'],info['target_test']['macro_accuracy_present_classes'],info['latency_ms_batch1_gpu_model_only_mean'],info['peak_cuda_memory_mb']])
        (HERE/'results'/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf8')
        del model;torch.cuda.empty_cache()
    for path,headers,rows in [('metrics.csv',['model','epoch','parameters','source_test_top1_prior_remote','target_val_top1','target_test_top1','target_test_top5','target_test_macro_accuracy_present_classes','model_gpu_latency_ms','peak_cuda_mb'],csv_rows),('per_class_metrics.csv',['model','split','label','samples','correct','accuracy'],per)]:
        with (HERE/'results'/path).open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.writer(f);w.writerow(headers);w.writerows(rows)
    print('DONE',flush=True)
if __name__=='__main__':main()
