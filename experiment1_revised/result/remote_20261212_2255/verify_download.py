"""Verify the extracted copy matches all original archive members before cleanup."""
import hashlib,json,sys,tarfile
from pathlib import Path
root=Path(__file__).resolve().parent
name=sys.argv[1]
assert name in ('basic','resnet','dscnn')
base=root/name
with tarfile.open(root/(name+'.part')) as ar:
    for obj in ar:
        p=base/obj.name
        if obj.isdir():continue
        assert obj.isfile() and p.resolve().is_relative_to(base.resolve()) and p.is_file()
        assert hashlib.sha256(ar.extractfile(obj).read()).digest()==hashlib.sha256(p.read_bytes()).digest()
folder,=(base/'result'/name).iterdir()
def load(p):return json.loads(p.read_text(encoding='utf8'))
report=load(folder/'summary.json')
assert report['selected_model']==name and report['official_test']['samples']==234228 and report['handwritten_test']['samples']==302
assert [r['epoch'] for r in load(folder/name/'history.json')]==list(range(1,51))
assert (folder/name/'best.pt').stat().st_size>1000000 and (folder/name/'last.pt').stat().st_size>1000000
print('Verified',name)

