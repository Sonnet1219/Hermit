# Table 1 实验与续跑记录

本地目录为 `D:\ProcedureMix\Hermit`，分支为 `Glofy_A100`，作者代码基线为 `6c18028c4ff47bf72d54c028669952b80ea12cd4`。服务器项目位于 `/workspace/Hermit`。本轮只使用原版固定种子 0。三个模型均优先 HERMIT，然后是 AlphaEdit 和 Unedited。剩余方法保留在清单中。

## 查看进度

[progress.csv](progress.csv) 有 66 行任务，每行末尾是对应命令。每个模型各有 11 种设置和两套数据。排除了额外的 AlphaEdit 绝对阈值、Llama 旧版 HERMIT 和两组非主表 NAS 结果。

- `verified` 表示日志完整，2,000 个 ID 与原实验顺序一致、无重复，全部分数有效，且均值与日志的两位小数吻合。查看 [独立结果目录](../logs/multi_seed_log/README.md)。
- `running` 表示上次同步时仍在运行。每 100 条编辑、每 200 条评测打印进度。编辑全部完成后才开始评测。未编辑组不执行编辑。
- `pending` 表示尚未运行。`waiting_weights` 表示等待指定版本权重。`failed`、`interrupted` 或 `check_required` 的记录不能作为主表结果。
- 时间均为 UTC。以本机 `out/a100/watch.log` 最新同步时间为准。SSH 断开后如果进度停止，先在远程检查 `tail -n 10 out/a100/queue.log`、`tail -n 3 out/a100/runs/*.log` 与 `nvidia-smi`。确认实例已经回收时才把未完成的组标为中断。

## 原版实验设置

Python 3.11.15、PyTorch 2.8.0+cu128、Transformers 4.57.1，A100 80GB PCIe。使用 [作者说明](../README.md) 的模型版本、数据集与评测代码，BF16，前 2,000 条，每批 100，按顺序累计编辑。评测步长 1，CounterFact 每 10 条做生成测试。三个主指标在 CSV 中以百分数表示，保留四位小数，日志保持原样。使用作者主表日志打印的上下文模板。Qwen3-4B 的统计量初始化运行了 10 条，排序写入后跳过与主表无关的额外损伤分析，初始化结果不进表。其他模型也只需要生成排名文件。权重快照仅用于恢复和分析，不进入 Git。

1. 在新服务器按仓库说明准备模型和数据，安装依赖并生成 `data/benchmarks/mquake_seq.json`。提前缓存 WikiText-103 的 `wikitext-103-raw-v1` 训练集，脚本默认离线运行。Llama 必须使用获准访问的指定权重。
2. 从仓库根目录执行 `bash multi_seed_log/prepare.sh cf2k edit`。参数 `cf2k`、`q25`、`lcf2k` 分别对应 Qwen3-4B、Qwen2.5-7B-Instruct、Llama-3.1-8B-Instruct。zsRE 还需把第二个参数换成 `nq` 生成原始模型参考答案。AlphaEdit、Unedited 等需要 `linear` 生成五层统计量。NAS、SUIT 的额外文件按原 README 准备，Qwen2.5 zsRE 的 NAS 使用 7–11 层。
3. 按进度表挑选未完成的一行，例如 `bash multi_seed_log/run.sh cf2k hermit mcf`。启动前先核实新服务器已有文件是否完整，避免覆盖同名任务。中断的旧日志单独归档，新的运行从原始模型开始。
4. Windows 在仓库根目录执行 `python multi_seed_log/sync.py Hermit-A100 <实际容器主机名>` 拉取日志并校验。指定 `--until` 和含时区的结束时间可持续拉取，`--checkpoints` 将完整权重快照保存到本地并检查 SHA-256。只使用核对过的主机。正式日志位于 `logs/multi_seed_log/main`，作者原始结果位于 `logs/main`。本地 `out/a100/runs` 存放进度快照、运行设置和不完整结果，全部由 Git 忽略。
5. 完整的 `_dW2000.pt` 可配合同一模型、同一编辑器和同一输入使用 `SE_LOAD_DW` 从头重新评测。该路径会丢失编辑诊断字段，应与原始完整运行分开标注。中途的 500、1,000 次快照不能直接续接剩余编辑。没有完整快照时，重跑该组，不拼接结果。恢复时同时检查可用磁盘、剩余租期和本机同步进程。

在仓库根目录运行 `python multi_seed_log/compare.py` 可根据两边的逐条记录更新[结果对照](RESULTS.md)，只比较已验收的组，不改进度。运行 `python multi_seed_log/progress.py` 可重建表格。在只有 Git 记录的新目录中，会保留原来的运行时间、已记录的中断进度，将缺少本机运行文件的 `running` 组标为 `check_required`。`local_checkpoint` 仅列出当前电脑实际保存的权重快照。更换实例重跑同名任务前，将旧的同名工作文件连同状态标记移出本机和服务器的 `out/a100/runs`，避免混用。
