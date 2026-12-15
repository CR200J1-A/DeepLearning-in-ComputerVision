#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
umask 077
export TZ=Asia/Shanghai PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
py="$HOME/miniconda3/envs/d2l-pytorch-311/bin/python"
exec 9>run.lock
flock -n 9 || exit 1
trap 'echo "failed at line $LINENO" > FAILED' ERR
while [[ $(stat -c%s Gnt1.1Test.zip) -lt 479659120 || $(stat -c%s Gnt1.1TrainPart1.zip) -lt 919543940 || $(stat -c%s Gnt1.1TrainPart2.zip) -lt 966309492 ]]; do sleep 5; done
tr -d '\r' < casia_hashes_2255.txt | sha256sum -c -
mkdir -p dataset/CASIA-HWDB1.1/{train,test}
for z in Gnt1.1Train*.zip; do unzip -qn "$z" -d dataset/CASIA-HWDB1.1/train; done
unzip -qn Gnt1.1Test.zip -d dataset/CASIA-HWDB1.1/test
PYTHONPATH=code "$py" - <<'PY'
from train_full import *
import torchvision,platform
print(platform.python_version(),torch.__version__,torchvision.__version__)
for name,count,expected in [('train',240,938679),('test',60,234228)]:
    files=sorted((DEFAULT_DATA/name).glob('*.gnt'))
    assert len(files)==count,len(files)
    idx=cached_index(files,ROOT/'dataset/index_full'/(name+'.npz'))
    assert len(idx[0])==expected
print('indexes ready')
PY
nvidia-smi --query-gpu=index,name,uuid,memory.free,utilization.gpu --format=csv
train_one(){
    local name=$1 gpu=$2
    local -a args=(--models "$name" --output "result/$name" --epochs 50 --batch-size 128 --workers 6 --device cuda)
    local cfg
    cfg=$(find "result/$name" -name config.json -print -quit 2>/dev/null || true)
    if [[ -n "$cfg" ]]; then args=(--resume "$(dirname "$cfg")"); fi
    echo "$(date -Is) starting $name on GPU $gpu"
    CUDA_VISIBLE_DEVICES="$gpu" "$py" code/train_full.py "${args[@]}" >>"logs/$name.log" 2>&1 || return 1
    cfg=$(find "result/$name" -name config.json -print -quit)
    test -s "$(dirname "$cfg")/summary.json" || return 1
    tar -cf "$name.tar.tmp" "result/$name" "logs/$name.log" code/train_full.py run.sh || return 1
    mv "$name.tar.tmp" "$name.tar" || return 1
    sha256sum "$name.tar" > "$name.sha256.tmp"
    mv "$name.sha256.tmp" "$name.sha256"
    echo "$(date -Is) finished $name"
}
train_one basic GPU-dc47580a-bba9-39de-9535-8e3eae0b1583 & a=$!
train_one resnet GPU-a39a3ef2-4f01-54f0-b1a2-ffccd97051e2 & b=$!
train_one dscnn GPU-0b1e87e7-3e65-570c-ec15-ae9d3997b5ce & c=$!
bad=0
for pid in "$a" "$b" "$c"; do wait "$pid" || bad=1; done
if [[ $bad == 0 ]]; then date -Is > DONE; else echo 'check model logs' > FAILED; fi
