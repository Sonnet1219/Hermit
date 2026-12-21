# Table 1 · A100 复现对照（seed 0）

已验证 8/66 组，每组 2,000 条。未完成的组见[进度表](progress.csv)。

三项依次为编辑成功率、泛化性、特异性。分数由两份逐条 JSONL 分别求均值，差值取本次减原版，最后才舍入。点击分数可查看完整日志。

| 模型 | 方法 | 数据集 | 本次（%） | 原版（%） | 差值（百分点） |
| --- | --- | --- | ---: | ---: | ---: |
| Qwen3-4B | HERMIT | CounterFact | [99.550 / 95.000 / 79.885](../logs/multi_seed_log/main/cf2k_step_v3f_mcf_c075.log) | [99.600 / 95.150 / 79.895](../logs/main/cf2k_step_v3f_mcf_c075.log) | -0.050 / -0.150 / -0.010 |
| Qwen3-4B | HERMIT | zsRE | [98.765 / 86.276 / 94.612](../logs/multi_seed_log/main/cf2k_v3f_zsre_c075.log) | [99.008 / 86.273 / 94.956](../logs/main/cf2k_v3f_zsre_c075.log) | -0.243 / +0.003 / -0.344 |
| Qwen2.5-7B-Instruct | HERMIT | CounterFact | [98.700 / 96.150 / 84.865](../logs/multi_seed_log/main/q25_v3f_mcf_c075.log) | [97.800 / 95.400 / 84.510](../logs/main/q25_v3f_mcf_c075.log) | +0.900 / +0.750 / +0.355 |
| Qwen2.5-7B-Instruct | HERMIT | zsRE | [99.654 / 93.618 / 89.263](../logs/multi_seed_log/main/q25_v3f_zsre_c075.log) | [99.593 / 93.673 / 90.700](../logs/main/q25_v3f_zsre_c075.log) | +0.060 / -0.055 / -1.438 |
| Qwen3-4B | AlphaEdit | zsRE | [95.330 / 76.982 / 76.319](../logs/multi_seed_log/main/cf2k_ae_zsre_c075.log) | [94.772 / 76.653 / 77.919](../logs/main/cf2k_ae_zsre_c075.log) | +0.558 / +0.329 / -1.600 |
| Qwen2.5-7B-Instruct | AlphaEdit | zsRE | [99.403 / 91.550 / 78.987](../logs/multi_seed_log/main/q25_ae_zsre_c075.log) | [99.339 / 91.012 / 81.300](../logs/main/q25_ae_zsre_c075.log) | +0.063 / +0.539 / -2.312 |
| Qwen3-4B | Unedited | zsRE | [32.011 / 31.087 / 98.081](../logs/multi_seed_log/main/cf2k_noedit_zsre.log) | [31.929 / 31.008 / 97.950](../logs/main/cf2k_noedit_zsre.log) | +0.083 / +0.079 / +0.131 |
| Qwen2.5-7B-Instruct | Unedited | zsRE | [36.449 / 35.343 / 94.856](../logs/multi_seed_log/main/q25_noedit_zsre.log) | [36.507 / 35.331 / 94.906](../logs/main/q25_noedit_zsre.log) | -0.057 / +0.012 / -0.050 |

两套数据的前两项取 `rewrite`、`paraphrase`。特异性在 CounterFact 取 `neighborhood`，在 zsRE 取 `neigh_agree`。Unedited 的前两项反映原始模型对目标答案的得分，没有执行编辑。

本次固定使用原日志中的上下文模板。原始日志含不同版本的实验代码，详见[版本说明](../logs/README.md#code-versions)和[复现设置](README.md)。单次运行的差值不能确定差异的原因。
