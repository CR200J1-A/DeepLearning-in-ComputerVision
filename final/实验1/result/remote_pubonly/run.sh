#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
umask 077
export TZ=Asia/Shanghai PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
py="$HOME/miniconda3/envs/d2l-pytorch-311/bin/python"
exec 9>run.lock
flock -n 9 || exit 1
trap 'echo "failed at line $LINENO" > FAILED' ERR

echo "$(date -Is) verifying CASIA zip archives"
tr -d '\r' < casia_hashes.txt | sha256sum -c -
mkdir -p dataset/CASIA-HWDB1.1/train dataset/CASIA-HWDB1.1/test logs result
for z in Gnt1.1Train*.zip; do unzip -qn "$z" -d dataset/CASIA-HWDB1.1/train; done
unzip -qn Gnt1.1Test.zip -d dataset/CASIA-HWDB1.1/test
tar -xf handwritten.tar -C dataset/

PYTHONPATH=code "$py" - <<'PY'
from train_full import *
import torchvision, platform
print(platform.python_version(), torch.__version__, torchvision.__version__)
for name, count, expected in [('train', 240, 938679), ('test', 60, 234228)]:
    files = sorted((DEFAULT_DATA / name).glob('*.gnt'))
    assert len(files) == count, len(files)
    idx = cached_index(files, ROOT / 'dataset/index_full' / (name + '.npz'))
    assert len(idx[0]) == expected
print('indexes ready')
PY

MIN_FREE_MIB=8192
MAX_RETRIES=3
POLL_SEC=20

# Pick best available GPU UUID not in the exclusion list.
# Priority: free_mem >= MIN_FREE_MIB, lowest utilization first, then highest free_mem.
pick_gpu() {
    local exclude="${1:-}"
    nvidia-smi --query-gpu=uuid,memory.free,utilization.gpu --format=csv,noheader,nounits \
    | awk -F',' -v min_mem="$MIN_FREE_MIB" -v excl="$exclude" '
        BEGIN { split(excl, arr, " "); for (i in arr) if (arr[i] != "") skip[arr[i]] = 1 }
        {
            gsub(/ /, "", $1); gsub(/ /, "", $2); gsub(/ /, "", $3);
            if ($1 in skip) next;
            if ($2 + 0 >= min_mem + 0) {
                # Sort key: low utilization first, then high free memory
                score = ($3 + 0) * 100000 - ($2 + 0);
                if (!found || score < best_score) {
                    found = 1; best_score = score; best_uuid = $1; best_mem = $2; best_util = $3;
                }
            }
        }
        END { if (found) print best_uuid " " best_mem " " best_util }
    '
}

log_sched() {
    echo "$(date -Is) $*" | tee -a logs/scheduler.log
}

declare -A PID_MAP GPU_MAP RETRIES_MAP STATUS_MAP
for m in basic resnet dscnn; do
    RETRIES_MAP[$m]=0
    STATUS_MAP[$m]="pending"
done

launch_model() {
    local name=$1 gpu=$2 free_mib=$3 util=$4
    local -a args=(--models "$name" --output "result/$name" --epochs 50 --batch-size 128 --official-weight 1.0 --workers 6 --device cuda)
    local cfg
    cfg=$(find "result/$name" -name config.json -print -quit 2>/dev/null || true)
    if [[ -n "$cfg" ]]; then
        args=(--resume "$(dirname "$cfg")")
        log_sched "RESUME $name on $gpu (free=${free_mib}MiB util=${util}% attempt=$((RETRIES_MAP[$name]+1)))"
    else
        log_sched "START $name on $gpu (free=${free_mib}MiB util=${util}%)"
    fi
    (
        set +e
        CUDA_VISIBLE_DEVICES="$gpu" "$py" code/train_full.py "${args[@]}" >>"logs/$name.log" 2>&1
        rc=$?
        if [[ $rc -ne 0 ]]; then exit $rc; fi
        cfg=$(find "result/$name" -name config.json -print -quit)
        test -s "$(dirname "$cfg")/summary.json" || exit 2
        tar -cf "$name.tar.tmp" "result/$name" "logs/$name.log" code/train_full.py run.sh || exit 3
        mv "$name.tar.tmp" "$name.tar" || exit 4
        sha256sum "$name.tar" > "$name.sha256.tmp" || exit 5
        mv "$name.sha256.tmp" "$name.sha256" || exit 6
    ) &
    PID_MAP[$name]=$!
    GPU_MAP[$name]="$gpu"
    STATUS_MAP[$name]="running"
}

active_gpus() {
    local out=""
    for m in basic resnet dscnn; do
        if [[ "${STATUS_MAP[$m]}" == "running" && -n "${GPU_MAP[$m]:-}" ]]; then
            out="$out ${GPU_MAP[$m]}"
        fi
    done
    echo "$out"
}

while true; do
    # Reap finished jobs
    all_done=1
    any_failed=0
    for m in basic resnet dscnn; do
        if [[ "${STATUS_MAP[$m]}" == "running" ]]; then
            if ! kill -0 "${PID_MAP[$m]}" 2>/dev/null; then
                wait "${PID_MAP[$m]}"
                rc=$?
                if [[ $rc -eq 0 && -f "$m.sha256" ]]; then
                    STATUS_MAP[$m]="done"
                    log_sched "DONE $m on ${GPU_MAP[$m]}"
                    GPU_MAP[$m]=""
                else
                    GPU_MAP[$m]=""
                    if [[ "${RETRIES_MAP[$m]}" -lt "$MAX_RETRIES" ]]; then
                        RETRIES_MAP[$m]=$((RETRIES_MAP[$m] + 1))
                        STATUS_MAP[$m]="pending"
                        log_sched "RETRY $m (rc=$rc, retry=${RETRIES_MAP[$m]}/$MAX_RETRIES) - will reschedule on freest GPU"
                    else
                        STATUS_MAP[$m]="failed"
                        log_sched "FAILED $m permanently after $MAX_RETRIES retries (rc=$rc)"
                    fi
                fi
            fi
        fi
        if [[ "${STATUS_MAP[$m]}" == "pending" || "${STATUS_MAP[$m]}" == "running" ]]; then
            all_done=0
        fi
        if [[ "${STATUS_MAP[$m]}" == "failed" ]]; then
            any_failed=1
        fi
    done

    if [[ $all_done -eq 1 ]]; then
        if [[ $any_failed -eq 0 ]]; then
            date -Is > DONE
            log_sched "ALL MODELS FINISHED"
        else
            echo "check logs/scheduler.log and model logs" > FAILED
            log_sched "FINISHED WITH FAILURES"
        fi
        break
    fi

    # Schedule pending models dynamically onto best available distinct GPUs
    for m in basic resnet dscnn; do
        if [[ "${STATUS_MAP[$m]}" == "pending" ]]; then
            excl=$(active_gpus)
            pick=$(pick_gpu "$excl" || true)
            if [[ -n "$pick" ]]; then
                read -r gpu free_mib util <<< "$pick"
                launch_model "$m" "$gpu" "$free_mib" "$util"
            else
                log_sched "WAIT $m: no distinct GPU with >=${MIN_FREE_MIB}MiB free"
            fi
        fi
    done

    sleep "$POLL_SEC"
done
