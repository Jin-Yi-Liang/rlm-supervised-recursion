# Plan-RLM 的 GPT-5 OOLONG-Synth 131K 入口

入口沿用 Planning-Only 的全局计划、Root/Child Agent、持久化 REPL、任务结果提交及并行调度。Root 接收原始问题，REPL 持有完整的 `context_window_text`。评分器在运行结束后单独读取 `answer`。

## 论文配置与预实验配置

| 配置项 | RLM 论文 | 此入口默认设置 |
| --- | --- | --- |
| Root 和子调用 | GPT-5 和 GPT-5-mini | `gpt-5-2025-08-07` 和 `gpt-5-mini-2025-08-07`，论文未列出快照 ID |
| Reasoning effort | Root 为 medium，子模型的值未在公开配置中核实 | Root 和 Child 均为 medium，Child 的值是预实验设定 |
| 采样与接口 | GPT-5 使用默认采样参数，费用按 OpenAI 计算 | 官方 Chat Completions，省略 temperature、top_p 等采样参数 |
| 上下文窗口 | 论文图 1 以 272K 标记 GPT-5 输入边界 | 入口采用两个快照的官方总窗口上限 400,000，按最大输出额度为会话输入保留 272,000 |
| 单请求输出 | 对应主表的生成上限未核实 | 两者均为官方上限 128,000，包含推理 Token，可用 `--max-output-tokens` 调整 |
| 数据 | TREC-Coarse，131K，50 题 | 官方 validation，`trec_coarse`，`context_len=131072`，固定数据修订，本地 50 题 |
| 样本 | 公开材料未给出这组 GPT-5 实验的逐题 ID 和顺序 | 固定数据的原始行序，默认首题 `17000208` |
| 评分 | 原始 OOLONG Score，数字按误差指数衰减 | 固定官方 OOLONG-Synth 评分器，无模型裁判 |
| 执行方式 | 主表 RLM 深度为 1，子调用为独立 LM 调用 | Plan-RLM 完整 Child Agent，Root 和每个 Child 各 100 步，并发 4，64 个任务，1,000 次请求，10,000,000 Token 共用预算，每格最多 1,024 次工具调用 |
| 超时和费用预算 | 对应主表的请求超时和单题预算未核实 | 模型 HTTP 请求超时 300 秒，REPL 每格 45 秒，单题默认 3,600 秒 |

论文 v3 主表的原版 RLM 深度 1 给出 OOLONG 56.0，以及每题 API 费用 0.43 ± 0.85 USD。公开推理库的论文时期版本未提供这个实验的 50 题 ID 文件。后续公开的 Qwen3-30B 配置使用 validation 131072、25 个样本，可作为数据分组旁证。 [RLM 论文 §3–4](https://arxiv.org/html/2512.24601v3#S3) · [RLM 早期版本的评分说明](https://arxiv.org/html/2512.24601v1#S2.SS1) · [论文时期推理库](https://github.com/alexzhang13/rlm/tree/03a1774e72cc2341753d7aa2c107928b036fab0f) · [后续 Qwen 评测配置](https://github.com/alexzhang13/rlm/blob/d04208afbad29ca675ab13478c40ee8bebc84bfe/training/configs/rlm-qwen3-30b-example.toml#L93)

在 `rlm-harness` 核查的 validation split 有 1,300 行，七个分片的 SHA-256 与修订 `49898a421f4b14f2c9cae084d2d270f930ff4c90` 一致。符合条件的 50 题按原始行序选取，首题位于全 split 的零基索引 1050，题型为 `TASK_TYPE.MOST_FREQ`，答案类型为 `ANSWER_TYPE.LABEL`。随后运行仍会验证全部分片并保存实际选中问题及上下文的 SHA-256。 [固定版本数据集](https://huggingface.co/datasets/oolongbench/oolong-synth/tree/49898a421f4b14f2c9cae084d2d270f930ff4c90) · [固定版本评分器](https://github.com/abertsch72/oolong/blob/0bb7eabe839218fee7fe8d007f41cfc2fd3ae24c/src/eval/eval_helpers.py)

## 本地验证

```bash
uv sync --locked --extra openai-oolong --group test
uv run --locked --extra openai-oolong pytest -q tests/test_openai_oolong.py tests/test_planning_only.py
```

对真实数据做只读检查时使用 `--dry-run`。输出目录必须是新目录，`--case-limit` 默认是 1。

```bash
uv run --locked --extra openai-oolong python -m examples.planning_only_oolong_synth \
  --dataset-path /workspace/rlm-repro/data/raw/oolong_synth_paper/data \
  --case-id 17000208 --case-limit 1 --dry-run \
  --out /workspace/rlm-supervised-recursion/runs/oolong-synth-131k-data-audit
```

## 获得运行授权后的单题命令

在集群检出目录中执行。以进程环境变量 `OPENAI_API_KEY` 注入密钥。入口先用两个模型的 Retrieve 端点核验权限，再开始推理。首次初始化 tiktoken 需要可用的 `o200k_base` 词表缓存，或通过允许的网络出口获取词表。代理使用显式配置，校验 TLS，SDK 重试次数为 0。

```bash
uv run --locked --extra openai-oolong python -m examples.planning_only_oolong_synth \
  --dataset-path /workspace/rlm-repro/data/raw/oolong_synth_paper/data \
  --case-id 17000208 --case-limit 1 \
  --proxy http://github-proxy.adviser-jyl-qwen35.svc.cluster.local:7890 \
  --deadline-seconds 3600 \
  --out /workspace/rlm-supervised-recursion/runs/oolong-synth-131k-gpt5-pilot
```

在 Root 和 Subagent 都使用 GPT-5 的对照实验中，加入 `--sub-model gpt-5-2025-08-07`。费用仍按实际模型和角色汇总。

另获全量实验授权后，使用相同命令，移除 `--case-id 17000208`，把 `--case-limit 1` 改成 `--case-limit 50`，并指定新输出目录。固定的两个快照均计划于 2026-12-11 停用。请在执行当日核验快照可用性和标准费率。 [OpenAI 停用计划](https://developers.openai.com/api/docs/deprecations) · [GPT-5](https://developers.openai.com/api/docs/models/gpt-5) · [GPT-5 mini](https://developers.openai.com/api/docs/models/gpt-5-mini)

## 日志和统计口径

- `config.json`、`dataset_manifest.json` 和 `pricing.json` 记录 Git 修订、代理协议及地址、数据哈希、执行设置和价格版本。`--pricing-config` 接受同结构的标准价格 JSON。
- 单题目录沿用 `outcome.json`、`metrics.json`、`events.jsonl`、`agents/`、`plans/`、`artifacts/`、`task-ledger.json` 和 `accepted-receipts.json`。每个 `wire/` 请求目录含 `request.json`、可用的 `response.json`、`usage-cost.json` 或错误记录。官方响应提供推理 Token 计数；可见的消息正文、工具输入和输出由原轨迹记录。
- `evaluation.json` 保存标准答案、提交答案、官方解析结果及分数。格式有效性采用官方解析置信度规则的近似标记。运行未提交答案时保留未评分状态。
- 费用使用 OpenAI 实际 Usage 和 Decimal，推理 Token 已计入输出，缓存输入按对应费率从总输入中拆出。响应提供有效输入计数但省略缓存明细时，按零缓存计费。缺失 Usage 的请求费用为空，已知费用保留为下界，并保留请求和响应标识供账单核对。请求发送前用 tiktoken 按模型估算输入。
- 两级 `cost_summary.json` 汇总单题及整批统计。单题总体标准差为零，样本标准差为空；遇到未知费用或批次提前结束时，整批均值和标准差为空。Case 用实际墙钟时间，模型、工具及 Child 任务的累积耗时单列，可能覆盖并行区间。 [OpenAI 标准计费表](https://developers.openai.com/api/docs/pricing)
