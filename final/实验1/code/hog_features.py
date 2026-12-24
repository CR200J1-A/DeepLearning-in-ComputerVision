"""Build fixed HOG descriptors in GNT order, preserving train_full.py writer splits."""
from pathlib import Path
import json
import numpy as np
from PIL import Image, ImageOps
from concurrent.futures import ProcessPoolExecutor
from itertools import islice

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'result'/'hog_mlp'
CACHE=ROOT/'dataset'/'hog_cache'
SPLIT=ROOT/'result/full_casia/20261210_184831/data_split.json'

def resize(im):
    im=ImageOps.contain(im.convert('L'),(64,64))
    canvas=Image.new('L',(64,64),255)
    canvas.paste(im,((64-im.width)//2,(64-im.height)//2))
    return np.asarray(canvas)

def read_writer(job):
    path,offsets,widths,heights=job
    buf=path.read_bytes()
    images=np.empty((len(widths),64,64),np.uint8)
    for i,(o,w,h) in enumerate(zip(offsets.tolist(),widths.tolist(),heights.tolist())):
        images[i]=resize(Image.frombytes('L',(w,h),buf[o:o+w*h]))
    return images

def hog(images):
    import torch
    x=images.float()/255
    # Match the original NumPy stencil including one-sided boundary differences.
    gx=torch.empty_like(x)
    gy=torch.empty_like(x)
    gx[:,:,1:-1]=x[:,:,2:]-x[:,:,:-2]
    gy[:,1:-1,:]=x[:,2:,:]-x[:,:-2,:]
    gx[:,:,0]=x[:,:,1]-x[:,:,0]
    gx[:,:,-1]=x[:,:,-1]-x[:,:,-2]
    gy[:,0,:]=x[:,1,:]-x[:,0,:]
    gy[:,-1,:]=x[:,-1,:]-x[:,-2,:]
    mag=torch.hypot(gx,gy)
    pos=torch.atan2(gy,gx)*(9/torch.pi)
    lower=pos.floor()
    frac=pos-lower
    idx=lower.long()%9
    cells=torch.arange(64,device=x.device)//8
    cell=9*(cells[:,None]*8+cells[None,:])
    hist=x.new_zeros((len(x),64*9))
    for k,v in [(idx,mag*(1-frac)),((idx+1)%9,mag*frac)]:
        hist.scatter_add_(1,(cell+k).flatten(1),v.flatten(1))
    blocks=hist.view(-1,8,8,9).unfold(1,2,1).unfold(2,2,1)
    blocks=blocks.permute(0,1,2,4,5,3).reshape(-1,49,36)
    def norm(z):
        return z/(z.square().sum(-1,keepdim=True)+1e-10).sqrt()
    return norm(norm(blocks).clamp(max=.2)).flatten(1)

def jobs(split,part):
    source='test' if part=='test' else 'train'
    import train_full as tf
    paths=sorted((tf.DEFAULT_DATA/source).glob('*.gnt'))
    ids,offs,w,h,tags=tf.cached_index(paths,ROOT/'dataset/index_full'/(source+'.npz'))
    lut=np.full(65536,-1,np.int64)
    for tag in np.unique(tags):
        lut[tag]=split['class_to_idx'][int(tag).to_bytes(2,'big').rstrip(bytes(1)).decode('gb18030')]
    result=[]; labels=[]
    for i,p in enumerate(paths):
        if p.stem not in split[part+'_writers']: continue
        a,b=np.searchsorted(ids,[i,i+1])
        result.append((p,offs[a:b],w[a:b],h[a:b]))
        labels.append(lut[tags[a:b]])
    return result,np.concatenate(labels)

def main():
    import torch,time
    from train_full import HandwrittenDataset,HAND
    CACHE.mkdir(exist_ok=True);OUT.mkdir(exist_ok=True)
    split=json.loads(SPLIT.read_text(encoding='utf8'))
    device='cuda' if torch.cuda.is_available() else 'cpu'
    print(device,flush=True)
    with ProcessPoolExecutor(6) as pool:
        for part in ['train','val','hand_val','hand_test','test']:
            start=time.perf_counter()
            target=CACHE/(part+'.npy')
            if part.startswith('hand'):
                ds=HandwrittenDataset(HAND/('validation' if part=='hand_val' else 'test')/'characters',split['class_to_idx'],resize)
                y=np.array([v for p,v in ds.samples])
                batches=iter([np.stack([ds[i][0] for i in range(len(ds))])])
            else:
                tasks,y=jobs(split,part)
                # Limit outstanding work to bound host memory.
                def stream():
                    it=iter(tasks)
                    while group:=list(islice(it,24)):
                        yield from pool.map(read_writer,group)
                batches=stream()
            assert len(y)==split['samples'][part] and min(y)>=0
            tmp=CACHE/(part+'.tmp.npy')
            arr=np.lib.format.open_memmap(tmp,mode='w+',dtype=np.float16,shape=(len(y),1764))
            n=0
            for j,batch in enumerate(batches):
                for section in torch.from_numpy(batch).split(1024):
                    arr[n:n+len(section)]=hog(section.to(device)).half().cpu().numpy()
                    n+=len(section)
                if j%16==0:print(part,n,round(time.perf_counter()-start,1),flush=True)
            assert n==len(y)
            arr.flush();del arr
            np.save(CACHE/(part+'_labels.npy'),y)
            tmp.replace(target)
            print(part,n,'done',time.perf_counter()-start,flush=True)

if __name__=='__main__':main()

