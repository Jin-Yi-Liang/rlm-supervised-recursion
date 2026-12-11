#!/bin/bash
set -euo pipefail
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export LH_STOP_EPOCH=$(( $(date +%s) + 42600 ))
export PYTHONPATH=/code
cd /code
sha256sum -c --quiet source.sha256
python run.py --validate
wait_for_weights() {
    local marker="$1" expected="$2" stop="$3" interval="$4"
    local next_message=0 now
    while true; do
        now=$(date +%s)
        if (( now >= stop )); then
            echo "Weights were not ready within this GPU allocation" >&2
            return 75
        fi
        if [[ -r "$marker" ]] && [[ $(cat "$marker") == "$expected" ]]; then
            echo "Verified BF16 weights ready; starting inference setup"
            return 0
        fi
        if (( now >= next_message )); then
            echo "Waiting on CPU download and verification of BF16 weights"
            next_message=$((now + 300))
        fi
        sleep "$interval"
    done
}
# The Pod's 12-hour cap remains unchanged. Do not start vLLM if fewer than
# three minutes are left after the artifact becomes available.
wait_for_weights /weights/READY 37561816e66b5b9153b1b64c10968c18c1e6f4a0 "$((LH_STOP_EPOCH - 180))" 10
python -c 'import rlm.supervised_rlm, ctypes; ctypes.CDLL("libseccomp.so.2")'
echo "Starting Qwen BF16"
vllm serve /weights --served-model-name Qwen/Qwen3.8-27B --host 127.0.0.1 --port 8000 \
    --dtype bfloat16 --max-model-len 163840 --max-num-seqs 1 --gpu-memory-utilization 0.93 \
    --reasoning-parser qwen3 --limit-mm-per-prompt '{"image":0,"video":0}' \
    >> /results/vllm.log 2>&1 &
server=$!
trap 'kill "$server" 2>/dev/null || true' EXIT
for ((n=0; n<300; n++)); do
    if ! kill -0 "$server" 2>/dev/null; then tail -60 /results/vllm.log; exit 1; fi
    if curl -fsS http://127.0.0.1:8000/health >/dev/null 2>&1; then break; fi
    sleep 5
done
curl -fsS http://127.0.0.1:8000/health
python run.py
