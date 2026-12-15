"""Evaluate a frozen, pre-selected BasicCNN on the same examples as HOG."""
from hog_features import SPLIT,CACHE,jobs,read_writer,resize
from train_full import ROOT
OUT=ROOT/'result/basic_remote_analysis'
OUT.mkdir(exist_ok=True)
import numpy as np
import json
from concurrent.futures import ProcessPoolExecutor

def main():
    import torch
    from train_full import BasicCNN,HAND,HandwrittenDataset
    split=json.loads(SPLIT.read_text(encoding='utf8'))
    ck=torch.load(ROOT/'result/remote_20261212_2255/basic/result/basic/20261212_230023/basic/best.pt',map_location='cpu',weights_only=True)
    assert ck['class_to_idx']==split['class_to_idx']
    device='cuda' if torch.cuda.is_available() else 'cpu'
    model=BasicCNN(len(ck['class_to_idx']))
    model.load_state_dict(ck['model_state_dict'])
    model.to(device).eval()
    results={'epoch':ck['epoch'],'params':sum(p.numel() for p in model.parameters())}
    with ProcessPoolExecutor(4) as pool,torch.inference_mode():
        for name in ['test','hand_test']:
            if name=='test':
                inputs,y=jobs(split,name)
                batches=pool.map(read_writer,inputs)
            else:
                ds=HandwrittenDataset(HAND/'test/characters',split['class_to_idx'],resize)
                batches=[np.stack([ds[i][0] for i in range(len(ds))])]
                y=np.array([v for p,v in ds.samples])
            assert np.array_equal(y,np.load(CACHE/(name+'_labels.npy')))
            preds=[]
            for j,batch in enumerate(batches):
                for x in torch.from_numpy(batch).split(128):
                    z=model((x[:,None].to(device).float()/255-.5)/.5)
                    preds.append(z.topk(5).indices.cpu().numpy())
                if j%10==0:print(name,j,flush=True)
            p=np.concatenate(preds)
            hit=p==y[:,None]
            np.savez_compressed(OUT/('basic_'+name+'.npz'),labels=y,predictions=p)
            results[name]=dict(n=len(y),correct=int(hit[:,0].sum()),accuracy=float(hit[:,0].mean()),top5=float(hit.any(1).mean()))
    print(results)
    (OUT/'basic_frozen.json').write_text(json.dumps(results,indent=2),encoding='utf8')

if __name__=='__main__':main()
