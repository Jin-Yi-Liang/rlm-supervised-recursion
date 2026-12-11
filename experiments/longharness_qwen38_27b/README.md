# LongHarness × D-RLM × Qwen3.8-27B (BF16)

This is the experiment code for the 200-instance LongHarness run on one A800
80 GB with Qwen3.8-27B in unquantized BF16. The harness is the
`experiment/planning-only-thinking` version at
`a8095931933f0b9d7c8b20c5a500044813e8ec4b`, without a separate Supervisor.

- Benchmark: [LongHarness](https://arxiv.org/abs/2609.38137v1), using the
  [full 200-instance dataset](https://huggingface.co/datasets/StringNLP/longharness)
  at revision `d6339b6ebacc500569ff1743eeb1c482f772279e`.
- Model: [Qwen3.8-27B on ModelScope](https://modelscope.cn/models/Qwen/Qwen3.8-27B),
  revision `6e218df9c23850fe143662112737b1fcb62ee880`. The 18 weight-shard hashes
  match Hugging Face revision `37561816e66b5b9153b1b64c10968c18c1e6f4a0`.
- Paper settings: medium reasoning effort, 3M cumulative input/output tokens
  per instance, and official exact accuracy. The local vLLM window is
  163,840 tokens; agent step limits and per-call limits are visible in `run.py`.
  These local settings are not claimed to match unpublished evaluation details.

## Staging and launch

The example assumes a shared PVC mounted at `/workspace` in a CPU staging
environment. Run the following from this branch's checkout in that environment
(or transfer the staged files to the corresponding PVC paths). The existing
official dataset under `/workspace/longharness-data` is never mounted into the GPU
worker. Run staging in a fresh experiment workspace; do not overwrite an active
run.

```bash
d=experiments/longharness_qwen38_27b
b=/workspace/longharness-drlm-run
mkdir -p "$b/code" "$b/results" /workspace/models
python "$d/stage_inputs.py" /workspace/longharness-data /workspace/longharness-drlm-inputs
cp -R rlm "$b/code/"
cp "$d/run.py" "$d/start.sh" "$b/code/"
cp "$d/report.py" "$d/prefetch-modelscope.py" "$b/"
(cd "$b/code" && find rlm -type f ! -path '*/__pycache__/*' -print0 | sort -z | xargs -0 sha256sum > source.sha256)
python "$b/code/run.py" --validate --input /workspace/longharness-drlm-inputs
nohup python -u "$b/prefetch-modelscope.py" >"$b/prefetch-modelscope.log" 2>&1 </dev/null &
```

The downloader writes to `/workspace/models/Qwen3.8-27B-37561816` and sets
`READY` only after all downloaded files pass verification. Before submitting,
ensure this weights directory exists so the GPU Pod can mount it. Select your
own namespace and, if needed, customize the example's queue, claim name, and
node selector. This template is for a Volcano/HAMi installation with admission
that translates the NVIDIA whole-card request; check that translation and the
12-hour Pod limit in the server-side dry run:

```bash
kubectl -n "$NS" create --dry-run=server -f "$d/volcano-job.yaml" -o yaml
kubectl -n "$NS" create -f "$d/volcano-job.yaml"
```

The Pod waits for the verified snapshot within its allocation, then starts
local-only vLLM and runs a preflight for medium-effort inference and token
accounting. The runner commits each completed instance atomically to the PVC.
A later allocation using the same PVC and settings skips completed instances.
It does not automatically submit another allocation if it times out.

## Scoring and cost

In the CPU environment with the official answers, run
`python /workspace/longharness-drlm-run/report.py --progress` for counts
or omit `--progress` to score once all 200 results exist. The final
`report.json` contains suite and macro accuracy, token counts, elapsed time,
and the paper-style estimate at $2.48 per million input tokens and $7.46 per
million output tokens. This is not a GPU bill; recorded interrupted attempts
are reported separately. Weights, gold answers, actual run artifacts, cluster
credentials, and configuration secrets are not part of this branch.
