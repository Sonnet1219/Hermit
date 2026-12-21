# HERMIT Table 1 on A100

This directory contains independent runs on an NVIDIA A100 80 GB PCIe. The directory name is historical. All jobs use the upstream seed 0 and the first 2,000 records, in order. The [run list](../../multi_seed_log/progress.csv) contains every Table 1 condition, including unfinished ones. Only rows marked `verified` count toward our results.

- `main/<run>.log` contains the raw combined output of the released benchmark. The accompanying `.jsonl` holds one record per evaluated case. Names correspond to [the upstream index](../README.md).
- `contexts/<model>.json` contains the exact six input templates used for that model. We reused the template strings printed in the upstream HERMIT log to control for hardware-dependent sampling. The Qwen3-4B seed-0 generator produced different text for three templates on our GPU. No benchmark outputs are used as predictions or reference answers.
- The [experiment notes](../../multi_seed_log/README.md) describe versions, recovery, and checks. We keep the original results in `logs/main/` unchanged.

The three reported percentages are the case means of `rewrite`, `paraphrase`, and either `neighborhood` (MultiCounterFact) or `neigh_agree` (zsRE). CounterFact uses mean per-token NLL comparisons. zsRE uses teacher-forced token accuracy and compares locality questions against the unedited model's own greedy answers. The zsRE `neighborhood` field scores a different target and is excluded from the main specificity column.
