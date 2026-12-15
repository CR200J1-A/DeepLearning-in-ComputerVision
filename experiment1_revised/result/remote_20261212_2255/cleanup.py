"""Remove only this run, after validating all three archives against the receiving computer."""
import fcntl,hashlib,sys,shutil,os
from pathlib import Path
root=Path('/home/ubuntu/casia_20261212_2255')
if not root.exists():
    print('ALREADY_ABSENT')
    sys.exit()
if root.is_symlink() or root.resolve()!=root or root.stat().st_ino!=4005384 or root.stat().st_uid!=os.getuid():
    raise RuntimeError('unexpected directory identity')
models=['basic','resnet','dscnn']
expected={'run.sh','run.lock','logs','code','result','dataset','transfer','__pycache__','DONE','train_full.py',
          'casia_hashes_2255.txt','casia_samples_2255.tar','Gnt1.1Test.zip','Gnt1.1TrainPart1.zip','Gnt1.1TrainPart2.zip'}
expected.update(n+s for n in models for s in ['.sha256','.tar'])
if set(p.name for p in root.iterdir())-expected: raise RuntimeError('unexpected files at run root')
if not (root/'DONE').is_file() or len(sys.argv)!=4:
    print('WAITING_FOR_ALL_RESULTS')
    sys.exit(2)
with (root/'run.lock').open() as lock:
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    for name,digest in zip(models,sys.argv[1:]):
        if hashlib.sha256((root/(name+'.tar')).read_bytes()).hexdigest()!=digest:
            raise RuntimeError('archive mismatch')
    if not shutil.rmtree.avoids_symlink_attacks: raise RuntimeError('unsafe filesystem')
    shutil.rmtree(root)
    if root.exists(): raise RuntimeError('cleanup incomplete')
    print('REMOVED_VERIFIED_RUN')

