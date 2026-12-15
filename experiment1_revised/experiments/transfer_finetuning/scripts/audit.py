from pathlib import Path
import sys,json,hashlib,csv,collections
import numpy as np
from PIL import Image
HERE=Path(__file__).resolve().parents[1]; ROOT=HERE.parents[1];sys.path.insert(0,str(ROOT/'code'))
import train_full as tf
R=ROOT/'result/remote_20261212_2255'; names=['basic','resnet','dscnn']
splits={n:json.loads((R/n/'result'/n/'20261212_230023/data_split.json').read_text(encoding='utf8')) for n in names}
split=splits['basic']; assert all(s['class_to_idx']==split['class_to_idx'] for s in splits.values())
assert all(s['train_writers']==split['train_writers'] and s['val_writers']==split['val_writers'] and s['test_writers']==split['test_writers'] for s in splits.values())
sets={k:set(split[k+'_writers']) for k in ['train','val','test']}; assert not (sets['train']&sets['val'])
results={'class_count':len(split['class_to_idx']),'saved_split_counts':split['samples'],'target_dirs':[p.name for p in tf.HAND.iterdir() if p.is_dir()],'target':{},'source':{}}
all_hash={}; pixel_hash={}
for name in ['validation','test']:
    base=tf.HAND/name/'characters'; ds=tf.HandwrittenDataset(base,split['class_to_idx'],lambda im: im)
    counts=collections.Counter(); sizes=collections.Counter(); modes=collections.Counter(); cross=[]
    for labeldir in sorted(base.iterdir()):
        if not labeldir.is_dir(): continue
        for p in labeldir.iterdir():
            if p.suffix.lower() not in ('.png','.jpg','.jpeg','.bmp'): continue
            counts[labeldir.name]+=1
            h=hashlib.sha256(p.read_bytes()).hexdigest(); all_hash.setdefault(h,[]).append((name,str(p)))
            with Image.open(p) as im:
                sizes[im.size]+=1;modes[im.mode]+=1
                gray=im.convert('L'); h=hashlib.sha256(str(gray.size).encode()+gray.tobytes()).hexdigest();pixel_hash.setdefault(h,[]).append((name,str(p)))
    results['target'][name]={'all_images':sum(counts.values()),'in_mapping':len(ds),'out_of_mapping':dict(ds.skipped),'class_counts':dict(counts),'modes':dict(modes),'sizes':{str(k):v for k,v in sizes.items()}}
    with (HERE/'results'/f'target_{name}_class_counts.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['label','count','in_mapping']);w.writerows((k,v,k in split['class_to_idx']) for k,v in sorted(counts.items()))
for source in ['train','test']:
    paths=sorted((tf.DEFAULT_DATA/source).glob('*.gnt')); idx=tf.cached_index(paths,ROOT/'dataset/index_full'/f'{source}.npz'); ids=idx[0]
    results['source'][source]={'gnt_files':len(paths),'total_records':len(ids),'writers_present':len({p.stem for p in paths})}
    for part in (['train','val'] if source=='train' else ['test']):
        missing=sets[part]-{p.stem for p in paths}; selected=np.array([p.stem in sets[part] for p in paths]); n=int(selected[ids].sum());results['source'][part+'_count']=n;results['source'][part+'_missing_writers']=sorted(missing)
results['cross_split_identical_files']=sum(1 for v in all_hash.values() if len({x[0] for x in v})>1)
results['cross_split_identical_grayscale_pixels']=sum(1 for v in pixel_hash.values() if len({x[0] for x in v})>1)
results['target_train_exists']=(tf.HAND/'train'/'characters').is_dir()
(HERE/'results/audit.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf8')
print(json.dumps({k:v for k,v in results.items() if k!='target'},ensure_ascii=False,indent=2),flush=True)
print('target',[(k,{x:v[x] for x in ['all_images','in_mapping','out_of_mapping']}) for k,v in results['target'].items()],flush=True)
