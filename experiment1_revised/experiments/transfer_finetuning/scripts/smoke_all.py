import sys
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).parent))
import train_transfer as t
for name,cls in t.NAMES.items():
 for strategy in ('head','partial','full'):
  m=cls(3926).cuda();g=t.configure(m,name,strategy);m.train();t.freeze_bn(m)
  frozen=[x for x in m.modules() if isinstance(x,torch.nn.modules.batchnorm._BatchNorm) and not any(p.requires_grad for p in x.parameters())]
  assert all(not x.training for x in frozen)
  y=m(torch.rand(2,1,64,64,device='cuda'));torch.nn.functional.cross_entropy(y,torch.tensor([0,1],device='cuda')).backward()
  assert all(p.grad is None for p in m.parameters() if not p.requires_grad)
  assert all(p.grad is not None for p in m.parameters() if p.requires_grad)
  print(name,strategy,sum(p.numel() for p in m.parameters() if p.requires_grad),'PASS',flush=True)
  del m,g,y;torch.cuda.empty_cache()
